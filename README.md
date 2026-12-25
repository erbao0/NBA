# NBA home-win predictor

Predicts the probability that the home team wins an NBA game, using each team's recent form, rest and head-to-head record. It compares logistic regression with XGBoost.

## Results

Tested on the most recent 1,710 games (4 March 2025 to 13 June 2026). The models were trained only on earlier games.

| Model | Accuracy | Log loss (lower is better) |
|---|---|---|
| Baseline: always pick the home team | 55.4% | – |
| Baseline: predict the average home-win rate | – | 0.687 |
| Logistic regression | **66.3%** | **0.612** |
| XGBoost | 65.4% | 0.617 |

Both models clearly beat the baselines. The gap between them is under one percentage point, which is too small to say one is really better.

The two most important features for XGBoost were the differences between the teams in average point margin and in win percentage over their last 15 games.

### Calibration

![Isotonic calibration curve](calibration_curve.png)

The chart compares XGBoost's raw probabilities with how often the home team actually won, on the validation games. Applying the isotonic correction made log loss on the test set worse (0.632 against 0.617), so the final predictions use the raw probabilities.

### Example prediction

For San Antonio v New York on 13 June 2026, the model gave San Antonio a 52.2% chance at home, close to a coin flip. New York won 94–90.

## How it works

1. **Data:** downloads every regular-season and playoff game from 2019-20 to 2025-26 with [`nba_api`](https://github.com/swar/nba_api), 8,879 games in total.
2. **Features:** builds 23 features for each game, using only games played before that date:
   - win percentage, points scored, points allowed and average point margin over the last 15 games
   - average margin in wins, and average margin against teams with a winning record
   - head-to-head results this season
   - days of rest and back-to-back games
3. **Split:** drops the first 45 days, when teams have little history, then trains on the earliest 80% of games and tests on the latest 20%. The last 5% of the training games are used for XGBoost early stopping and calibration.
4. **Output:** prints the results, saves the XGBoost model and draws the calibration chart.

## Run it

```
git clone https://github.com/erbao0/NBA.git
cd NBA
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python NBA_predictor.py
```

The first run downloads the data and builds the features, which takes a few minutes. Later runs reuse `games.parquet` and `training_data.parquet`. Delete both files to download newer games, or just `training_data.parquet` after changing the features.

To predict a different game, change the teams and date in the last `build_features(...)` call in `NBA_predictor.py`, and the labels printed below it.

## Limitations

- The model knows nothing about injuries, line-ups or travel.
- Play-in tournament games are not included.
- The decision not to calibrate was made using the test set. Making it on separate validation data would be cleaner.
