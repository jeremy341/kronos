# Kronos

Hour Detective model for Haggle. Predicts `hours_spent` from git history, code, and README signals.

*Some projects claim more hours than they took. This model finds the ghosts.*

Entry for [Haggle](https://haggle.hackclub.com/competitions/hour-detective/).
Predicts `hours_spent` (the hours a reviewer approved) from a project's git history, code, and README.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Training data lives at `train.csv` in the repo root (4,500 real projects, not committed). Only this file may be used for training. The haggle runner supplies `train.csv` and `test.csv` next to `predict.py`.

## Method

Scoring is RMSLE, so we train on `log_hours` and predict `exp(pred) - 1`.

- [x] Baseline: predict the median log-hours for every project
- [x] Gradient boosting (sklearn HistGradientBoostingRegressor) on the log1p target
- [x] Features: parsed ordinal buckets, one-hot categoricals, commit-shape ratios
- [x] 5-fold cross-validated RMSLE (`python predict.py --cv`)
- [ ] Feature work: README and code signals, hyperparameter search
- [ ] Ensemble with LightGBM / CatBoost if it helps CV

## Results

| Model | CV RMSLE |
|-------|----------|
| Constant median baseline | 0.9663 |
| Kronos (HistGradientBoosting), v1 | 0.6716 +/- 0.0108 |

CV is not the leaderboard. The public board scores 30% of the hidden set, and the final board uses the other 70%.

## Ship

`predict.py` is run on 500 hidden projects. It reads `train.csv` and `test.csv` from its own folder and writes `predictions.csv` with `project_id,hours_spent`. Keep it self-contained and reproducible.
