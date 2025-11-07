import os
import requests
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from dotenv import load_dotenv

# --- CONFIG ---
load_dotenv()
DATA_DIR = 'data'
MODELS_DIR = 'models'
API_KEY = os.getenv('API_KEY')
COMP_ID = 2021  # EPL competition ID
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# --- 1. DOWNLOAD EPL MATCH DATA ---
def download_data():
    url = f'https://api.football-data.org/v4/competitions/{COMP_ID}/matches'
    headers = {'X-Auth-Token': API_KEY}
    r = requests.get(url, headers=headers)
    r.raise_for_status()
    data = r.json()
    matches = []
    for m in data.get('matches', []):
        matches.append({
            'date': pd.to_datetime(m['utcDate']),
            'home_team': m['homeTeam']['name'],
            'away_team': m['awayTeam']['name'],
            'home_goals': m['score']['fullTime']['home'],
            'away_goals': m['score']['fullTime']['away']
        })
    df = pd.DataFrame(matches)
    df = df.dropna(subset=['home_goals', 'away_goals'])
    df = df.sort_values('date')
    return df

# --- 2. FETCH TEAM / PLAYER DATA ---
def get_team_stats():
    url = f'https://api.football-data.org/v4/competitions/{COMP_ID}/standings'
    headers = {'X-Auth-Token': API_KEY}
    r = requests.get(url, headers=headers)
    r.raise_for_status()
    data = r.json()
    stats = []
    for team in data['standings'][0]['table']:
        stats.append({
            'team': team['team']['name'],
            'points': team['points'],
            'goalsFor': team['goalsFor'],
            'avg_rating': float(team.get('rating', 7.0)),  # placeholder if rating exists
            'xg_sum': float(team.get('xG', 40.0))        # placeholder if xG exists
        })
    df = pd.DataFrame(stats)
    # Ensure numeric
    for col in ['points','goalsFor','avg_rating','xg_sum']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.fillna(0, inplace=True)
    return df

# --- 3. FEATURE ENGINEERING ---
def compute_features(df, team_stats):
    df['home_points'] = np.where(df.home_goals>df.away_goals,3,np.where(df.home_goals==df.away_goals,1,0))
    df['away_points'] = np.where(df.away_goals>df.home_goals,3,np.where(df.home_goals==df.away_goals,1,0))
    df['home_goal_diff'] = df['home_goals'] - df['away_goals']
    df['away_goal_diff'] = -df['home_goal_diff']

    # Rolling features (last 5 matches)
    home = df[['date','home_team','home_points','home_goal_diff']].rename(columns={'home_team':'team','home_points':'points','home_goal_diff':'gd'})
    away = df[['date','away_team','away_points','away_goal_diff']].rename(columns={'away_team':'team','away_points':'points','away_goal_diff':'gd'})
    long = pd.concat([home, away]).sort_values(['team','date'])
    long['points_last5'] = long.groupby('team')['points'].rolling(5, min_periods=1).sum().shift(1).reset_index(0,drop=True)
    long['gd_last5'] = long.groupby('team')['gd'].rolling(5, min_periods=1).sum().shift(1).reset_index(0,drop=True)
    longf = long[['date','team','points_last5','gd_last5']]

    df = df.merge(longf.rename(columns={'team':'home_team','points_last5':'home_points_last5','gd_last5':'home_gd_last5'}), on=['date','home_team'], how='left')
    df = df.merge(longf.rename(columns={'team':'away_team','points_last5':'away_points_last5','gd_last5':'away_gd_last5'}), on=['date','away_team'], how='left')

    # Merge squad features
    df = df.merge(team_stats.rename(columns={'team':'home_team','avg_rating':'home_rating','xg_sum':'home_xg'}), on='home_team', how='left')
    df = df.merge(team_stats.rename(columns={'team':'away_team','avg_rating':'away_rating','xg_sum':'away_xg'}), on='away_team', how='left')

    df.fillna(0, inplace=True)
    df['result'] = np.where(df.home_goals>df.away_goals,0,np.where(df.home_goals==df.away_goals,1,2))
    return df

# --- 4. TRAIN MODEL ---
def train_model(df):
    features = ['home_points_last5','away_points_last5','home_gd_last5','away_gd_last5',
                'home_rating','away_rating','home_xg','away_xg']
    X = df[features]
    y = df['result']
    train_mask = df['date'] < df['date'].quantile(0.8)
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    joblib.dump(model, os.path.join(MODELS_DIR,'epl_model.pkl'))
    return model, features

# --- 5. PREDICT SINGLE MATCH WITH EXPLANATION ---
def predict_match_single(model, features_list, df, team_stats_df, home_team, away_team):
    import shap
    import numpy as np
    import pandas as pd

    # --- Compute last 5 match stats ---
    def team_recent_stats(team):
        home = df[df['home_team'] == team].sort_values('date').tail(5)
        away = df[df['away_team'] == team].sort_values('date').tail(5)
        points_last5 = home['home_points'].sum() + away['away_points'].sum()
        gd_last5 = home['home_goal_diff'].sum() + away['away_goal_diff'].sum()
        return points_last5, gd_last5

    home_points_last5, home_gd_last5 = team_recent_stats(home_team)
    away_points_last5, away_gd_last5 = team_recent_stats(away_team)

    # --- Get team strength data ---
    try:
        home_stats = team_stats_df[team_stats_df['team'] == home_team].iloc[0]
        away_stats = team_stats_df[team_stats_df['team'] == away_team].iloc[0]
    except IndexError:
        print(f"Skipping {home_team} vs {away_team}: missing team stats.")
        return

    # Ensure numeric
    def to_num(x):
        try:
            if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                vals = [float(v) for v in x.strip("[]").split(",")]
                return sum(vals) / len(vals)
            return float(x)
        except Exception:
            return np.nan

    home_rating = to_num(home_stats.get('avg_rating', np.nan))
    away_rating = to_num(away_stats.get('avg_rating', np.nan))
    home_xg = to_num(home_stats.get('xg_sum', np.nan))
    away_xg = to_num(away_stats.get('xg_sum', np.nan))

    # --- Build feature vector ---
    feat_vector = pd.DataFrame([{
        'home_points_last5': home_points_last5,
        'away_points_last5': away_points_last5,
        'home_gd_last5': home_gd_last5,
        'away_gd_last5': away_gd_last5,
        'home_rating': home_rating,
        'away_rating': away_rating,
        'home_xg': home_xg,
        'away_xg': away_xg
    }])

    feat_vector = feat_vector.apply(pd.to_numeric, errors='coerce').fillna(0)

    # --- Predict probabilities ---
    proba = model.predict_proba(feat_vector)[0]

    # --- SHAP explainability ---
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(feat_vector)

    print(f"\nPrediction Explanation: {home_team} vs {away_team}")
    print(f"Home team last 5 matches: {home_points_last5} points, {home_gd_last5} goal diff")
    print(f"Away team last 5 matches: {away_points_last5} points, {away_gd_last5} goal diff")
    print(f"Home team strength: Rating {home_rating}, xG {home_xg}")
    print(f"Away team strength: Rating {away_rating}, xG {away_xg}")
    print(f"Predicted probabilities -> Home: {proba[0]*100:.1f}%, Draw: {proba[1]*100:.1f}%, Away: {proba[2]*100:.1f}%")

    # --- Print SHAP feature impacts safely ---
    print("\nFeature impact breakdown:")
    if isinstance(shap_values, list):
        # Multi-class models return list of arrays
        for c_idx, class_values in enumerate(shap_values):
            class_label = ["Home", "Draw", "Away"][c_idx] if len(shap_values) == 3 else f"Class {c_idx}"
            flat_vals = np.ravel(class_values[0])
            for i, feat in enumerate(features_list):
                val = float(flat_vals[i]) if i < len(flat_vals) else 0.0
                print(f"{feat}: {class_label} impact {val:.3f}")
    else:
        # Single-class / regression-style output
        flat_vals = np.ravel(shap_values)
        for i, feat in enumerate(features_list):
            val = float(flat_vals[i]) if i < len(flat_vals) else 0.0
            print(f"{feat}: Impact {val:.3f}")

    print("-------------------------------------------------------\n")

    return {
        'Home Win %': round(float(proba[0] * 100), 1),
        'Draw %': round(float(proba[1] * 100), 1),
        'Away Win %': round(float(proba[2] * 100), 1)
    }

# --- 6. PREDICT NEXT 10 MATCHES ---
def predict_next_round(model, features_list, df, team_stats_df):
    today = pd.Timestamp.now(tz='UTC')
    url = f'https://api.football-data.org/v4/competitions/{COMP_ID}/matches'
    headers = {'X-Auth-Token': API_KEY}
    r = requests.get(url, headers=headers)
    r.raise_for_status()
    data = r.json()

    upcoming = []
    for m in data.get('matches', []):
        match_date = pd.to_datetime(m['utcDate'])
        if match_date >= today:
            upcoming.append({
                'date': match_date,
                'home_team': m['homeTeam']['name'],
                'away_team': m['awayTeam']['name']
            })
        if len(upcoming)>=10:
            break

    for match in upcoming:
        predict_match_single(model, features_list, df, team_stats_df, match['home_team'], match['away_team'])

# --- MAIN ---
def main():
    print("Downloading EPL data...")
    matches = download_data()
    print("Fetching team stats...")
    team_stats = get_team_stats()
    print("Computing features...")
    df = compute_features(matches, team_stats)
    print("Training model...")
    model, features = train_model(df)
    print("Predicting next 10 matches...")
    predict_next_round(model, features, df, team_stats)

if __name__=='__main__':
    main()
