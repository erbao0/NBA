
from nba_api.stats.endpoints import leaguegamefinder
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from xgboost import XGBClassifier
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import time

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

if not Path('games.parquet').exists():
    Seasons = ['2019-20', '2020-21', '2021-22', '2022-23', '2023-24','2024-25', '2025-26']
    Season_types = ['Regular Season', 'Playoffs']
    all_games = []

    for season in Seasons:
        for season_type in Season_types:
            print(f"Fetching {season} {season_type}...")
            try:
                df = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                season_type_nullable=season_type
                ).get_data_frames()[0]
                df['SEASON_TYPE'] = season_type
                all_games.append(df)
                print(f"  Got {len(df)} rows")
            except Exception as e:
                raise SystemExit(f"Download failed for {season} {season_type}: {e}")
            time.sleep(1)

    games = pd.concat(all_games, ignore_index=True)
    games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
    games = games.drop_duplicates(subset = ['GAME_ID', 'TEAM_ABBREVIATION'])
    games = games.sort_values('GAME_DATE').reset_index(drop=True)
    games.to_parquet('games.parquet', index = False)

games = pd.read_parquet('games.parquet')

def build_features(home, away, game_date, games_df):
    game_date = pd.to_datetime(game_date)
    past = games_df[games_df['GAME_DATE'] < game_date]

    def last_n_games(team, n = 15):
        team_games = past[past['TEAM_ABBREVIATION'] == team]
        return team_games.sort_values('GAME_DATE', ascending = False).head(n)
    
    def win_perc(slice_df):
        if len(slice_df) == 0:
            return 0.5
        return(slice_df['WL'] == 'W').mean()
    
    def avg_margin_in_wins(slice_df):
        wins = slice_df[slice_df['WL'] == 'W']
        return wins['PLUS_MINUS'].mean() if len(wins) else 0.0
    
    def days_rest(team):
        team_games = past[past['TEAM_ABBREVIATION'] == team]
        if len(team_games) == 0:
            return 3.0
        last = team_games['GAME_DATE'].max()
        return float((game_date - last).days)
    
    def perf_vs_winners(team_recent):
        if len(team_recent) == 0:
            return 0.0
        opponents = team_recent['MATCHUP'].str.split().str[-1]
        winperc = {}
        for opp in opponents.unique():
            wl = past.loc[past['TEAM_ABBREVIATION'] == opp, 'WL']
            winperc[opp] = (wl == 'W').mean() if len(wl) else 0.5
        opp_winperc = opponents.map(winperc).to_numpy()
        vs_winners = team_recent[opp_winperc >= 0.5]
        return vs_winners['PLUS_MINUS'].mean() if len(vs_winners) else 0.0
    
    home_recent = last_n_games(home, 15)
    away_recent = last_n_games(away, 15)

    home_winperc = win_perc(home_recent)
    away_winperc = win_perc(away_recent)

    h_pts_allowed = (home_recent['PTS'] - home_recent['PLUS_MINUS']).mean() if len(home_recent) else 0.0
    a_pts_allowed = (away_recent['PTS'] - away_recent['PLUS_MINUS']).mean() if len(away_recent) else 0.0

    h_net = home_recent['PLUS_MINUS'].mean() if len(home_recent) else 0.0
    a_net = away_recent['PLUS_MINUS'].mean() if len(away_recent) else 0.0
    
    if game_date.month >= 10:
        season_start = pd.Timestamp(year=game_date.year, month=10, day=1)
    else:
        season_start = pd.Timestamp(year=game_date.year - 1, month=10, day=1)

    this_season = past[past['GAME_DATE'] >= season_start]
    ts_opp = this_season['MATCHUP'].str.split().str[-1]
    h2h = this_season[(this_season['TEAM_ABBREVIATION'] == home) & (ts_opp ==away)]
    h2h_home_wins = int((h2h['WL'] == 'W').sum())
    h2h_away_wins = int((h2h['WL'] == 'L').sum())
    
    home_rest = days_rest(home)
    away_rest = days_rest(away)

    features = {
        'home_last15_winperc':  home_winperc,
        'away_last15_winperc':  away_winperc,
        'home_last15_avg_pts': home_recent['PTS'].mean() if len(home_recent) else 0.0,
        'away_last15_avg_pts': away_recent['PTS'].mean() if len(away_recent) else 0.0,
        'winpct_diff':         home_winperc - away_winperc,
        'home_last15_pts_allowed':   h_pts_allowed,
        'away_last15_pts_allowed':   a_pts_allowed,
        'home_last15_net_rating':    h_net,
        'away_last15_net_rating':    a_net,
        'net_rating_diff':           h_net - a_net,
        'h2h_home_wins':             h2h_home_wins,
        'h2h_away_wins':             h2h_away_wins,
        'home_perf_vs_winners':      perf_vs_winners(home_recent),
        'away_perf_vs_winners':      perf_vs_winners(away_recent),
        'home_dominance_in_wins':    avg_margin_in_wins(home_recent),
        'away_dominance_in_wins':    avg_margin_in_wins(away_recent),
        'home_days_rest':            home_rest,
        'away_days_rest':            away_rest,
        'rest_diff':                 home_rest - away_rest,
        'home_back_to_back':         int(home_rest <= 1),
        'away_back_to_back':         int(away_rest <= 1),
        'home_hist_depth':           float(len(home_recent)),
        'away_hist_depth':           float(len(away_recent)),
    }

    return features

demo = build_features('LAL', 'LAC', '2026-05-18', games)
print("Sample features (LAL vs LAC):")
for key, value in demo.items():
    print(f"  {key:28s} {value}")

#features are the variables which we will train our model on to predict an outcome of a NBA game.

if not Path('training_data.parquet').exists():
    print("Building training set from history... (5-15 min, only runs once)")

    unique_games = games.drop_duplicates(subset='GAME_ID')[['GAME_ID', 'GAME_DATE']]
    training_rows = []

    for i, (_, g) in enumerate(unique_games.iterrows()):
        two_rows = games[games['GAME_ID'] == g['GAME_ID']]
        if len(two_rows) != 2:
            continue  # skip malformed games

        home_mask = two_rows['MATCHUP'].str.contains('vs.', regex=False)
        if home_mask.sum() != 1:
            continue  # skip games where home/away is ambiguous

        home_row = two_rows[home_mask].iloc[0]
        away_row = two_rows[~home_mask].iloc[0]

        features = build_features(
            home_row['TEAM_ABBREVIATION'],
            away_row['TEAM_ABBREVIATION'],
            g['GAME_DATE'],
            games,
        )
        features['game_date'] = g['GAME_DATE']
        features['home_won'] = 1 if home_row['WL'] == 'W' else 0
        training_rows.append(features)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1} / {len(unique_games)}")

    training_df = pd.DataFrame(training_rows)
    training_df.to_parquet('training_data.parquet', index=False)
    print(f"✓ Saved training set: {len(training_df)} rows")

training_df = pd.read_parquet('training_data.parquet').sort_values('game_date').reset_index(drop=True)
burn_cutoff = training_df['game_date'].min() + pd.Timedelta(days = 45)
before = len(training_df)
training_df = training_df[training_df['game_date'] >= burn_cutoff].reset_index(drop = True)
print(f"\nTraining set: {len(training_df)} games"
      f"(dropped {before - len(training_df)} burn-in rows) - " 
      f"home wins {training_df['home_won'].mean():.1%} of the time")

# train and test split
feature_cols = [c for c in training_df.columns if c not in ['game_date', 'home_won']]
split = int(len(training_df) * 0.8)
train, test = training_df.iloc[:split], training_df.iloc[split:]

val_split = int(len(train) * 0.95)
train_core, val = train.iloc[:val_split], train.iloc[val_split:]
# we have split the games into 95/5 where the 5% are the games (in chronological order thererfore 5% are the newest 5% games) we use this 5% to test whether we have to 
# early stop
# later XGBoost watches this 5% to decide when to stop adding trees (no more improvements on the error) 
# the calibration also uses this 5% later to fits its correction curve.

X_train, y_train = train[feature_cols], train['home_won']
X_core, y_core   = train_core[feature_cols], train_core['home_won']
X_val, y_val     = val[feature_cols], val['home_won']
X_test,  y_test  = test[feature_cols],  test['home_won']

print(f"Train: {len(X_train)} games ({train['game_date'].min().date()} → {train['game_date'].max().date()})")
print(f"Test:  {len(X_test)} games ({test['game_date'].min().date()} → {test['game_date'].max().date()})")

naive_home = np.full(len(y_test), y_train.mean())
print(f"\nBaseline (predict base rate): log loss { log_loss(y_test, naive_home):.3f}")
print(f"\nBaseline (always predict home): {y_test.mean():.3f} accuracy")

# Logistic regression
log_reg = make_pipeline(StandardScaler(), LogisticRegression(max_iter = 2000))
log_reg.fit(X_train, y_train)
lr_proba = log_reg.predict_proba(X_test)[:,1]
print(f"\nLogistic regression:")
print(f"  Accuracy: {accuracy_score(y_test, (lr_proba >= 0.5).astype(int)):.3f}")
print(f"  Log loss: {log_loss(y_test, lr_proba):.3f}")

# XGBoost
xgb = XGBClassifier(n_estimators = 600, max_depth = 4, learning_rate=0.03, subsample = 0.85, colsample_bytree = 0.85, min_child_weight = 5, reg_lambda = 1.0,
                    eval_metric = 'logloss', early_stopping_rounds = 40, n_jobs= -1, random_state=42)
# Xgb boost works like a building hundreds of small tree table (decision tree) essentially asking yes/no questions where the next tree is trained to correct errors of 
# the tree before it by learning small corrections such that by the end it all adds up to some final probability. 
# n_estimators - maximum number of trees
# max_depth - how deep each tree can grow
# learning rate - how big each correction is
# subsample - trains on random 85% of the sample prevents overtraining
# colsample_bytree - same idea as the subsample but for the features (only sees random 85% of the cols)
# min_child_weight - roughly how much data a tree needs before it can split off a new branch
# we have chosen Xbgboost along side logistic regression because logistic regression is an linear model which means that if our variables show non-linear relationships
# then logistic regression will incorrectly evaluate our final probability.

xgb.fit(X_core, y_core, eval_set = [(X_val, y_val)], verbose = False)
best_iter = getattr(xgb, 'best_iteration', None)
xgb_proba = xgb.predict_proba(X_test)[:,1]
print(f"\nXGBoost:")
if best_iter is not None:
    print(f"Best #tress (early stop): {best_iter +1}")
print(f"  Accuracy: {accuracy_score(y_test, (xgb_proba>= 0.5).astype(int)):.3f}") 
print(f"  Log loss: {log_loss(y_test, xgb_proba):.3f}")
print(f"Brier: {brier_score_loss(y_test, xgb_proba):.4f}")

# early stopping is in place, this means that after 40 (in this case) iterations we don't see an improvment in the accuracy of the model then it stops and the best
# iteration gives at iteration where it should've stopped at.

val_proba = xgb.predict_proba(X_val)[:,1]
iso = IsotonicRegression(out_of_bounds = 'clip')
iso.fit(val_proba, y_val)
xgb_proba_cal = iso.predict(xgb_proba)

raw_ll = log_loss(y_test, xgb_proba)
cal_ll = log_loss(y_test, np.clip(xgb_proba_cal, 1e-6, 1- 1e-6))
use_calibration = cal_ll < raw_ll
print(f" Log loss (isotonic-calibrated): { cal_ll:.3f}"
      f"{'kept - helps' if use_calibration else ' no improvement'}")


imp = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)
print(f"\nTop 10 features by XGBoost importance:")
print(imp.head(10).to_string())


joblib.dump(xgb, 'model.pkl')
joblib.dump(iso, 'calibrator.pkl')
joblib.dump(feature_cols, 'feature_cols.pkl')
joblib.dump(use_calibration, 'use_calibration.pkl')
print("\n✓ Saved trained model to model.pkl")

model = joblib.load('model.pkl')
calibrator = joblib.load('calibrator.pkl')
feature_cols = joblib.load('feature_cols.pkl')
use_calibration = joblib.load('use_calibration.pkl')
games = pd.read_parquet('games.parquet')

features = build_features('SAS', 'NYK', '2026-06-13', games)
features_df = pd.DataFrame([features])[feature_cols]

raw = model.predict_proba(features_df)[0,1]
prob_home_wins = float(calibrator.predict([raw])[0]) if use_calibration else float(raw)
print(f"SA (home) vs NY(away) on 2026-06-13")
print(f"  P(SA wins): {prob_home_wins:.1%}")
print(f"  P(NY wins): {1 - prob_home_wins:.1%}")

val_proba = np.asarray(val_proba)
y_val = np.asarray(y_val)

grid = np.linspace(0, 1, 200)
plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], '--', color='gray', label='No change (y = x)')
plt.plot(grid, iso.predict(grid), color='C1', lw=2.5,label='Isotonic correction curve')

bins = np.linspace(0, 1, 11)
idx = np.digitize(val_proba, bins) - 1
for b in range(10):
    mask = idx == b
    if mask.sum() > 0:
        plt.scatter(val_proba[mask].mean(), 
                    y_val[mask].mean(), 
                    s=20 + mask.sum(), color='C0', alpha=0.6, zorder=3) 
plt.scatter([], [], color='C0', alpha=0.6, label='Actual win rate per bin (size = #games)')

plt.xlabel("Model's raw probability")
plt.ylabel("Corrected / actual probability")
plt.title("Isotonic calibration: what the model said vs. what it should say")
plt.legend(loc='upper left', fontsize=9)
plt.xlim(0, 1); plt.ylim(0, 1)
plt.gca().set_aspect('equal')
plt.tight_layout()
plt.savefig('calibration_curve.png', dpi=120)
plt.show()