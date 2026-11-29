# Kronos

Kronos is a gradient-boosted model for the Haggle **Hour Detective** challenge. It predicts `hours_spent`, the hours a reviewer approved for a Hack Club project, from its git history, code, README, and live-site signals.

Some projects claim more hours than they took. Kronos tries to tell which ones.

## What the model does

- Reads `train.csv` (4,500 projects with approved hours) and fits a `HistGradientBoostingRegressor`.
- Trains on `log1p(hours_spent)`, which matches the RMSLE scoring.
- Builds features from the raw columns: parses the ordinal buckets (`6+`, `<1`), one-hot encodes the categoricals, and adds commit-shape ratios such as lines per commit and commits per active day.
- Reads `test.csv` and writes `predictions.csv` with `project_id,hours_spent`.

## How to run

Requires Python 3.13 (matching the haggle runner) or similar.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

Put `train.csv` and `test.csv` in the repo root, next to `predict.py`, then run:

```bash
python predict.py --cv          # 5-fold CV on train.csv: prints RMSLE vs. baseline
python predict.py               # fit on train.csv, write predictions.csv for test.csv
```

`train.csv` and `test.csv` are competition data and are not committed. The haggle runner supplies them next to `predict.py`.

## Results

5-fold cross-validated RMSLE on `train.csv`:

| Model | CV RMSLE |
|-------|----------|
| Constant median baseline | 0.9663 |
| Kronos v1 (HistGradientBoosting) | 0.6716 +/- 0.0108 |

CV is not the leaderboard. The public board scores 30% of the hidden set, and the final board uses the other 70%.

## Ideas not yet tried

- Feature work on README and code signals
- Hyperparameter search
- Ensemble with LightGBM or CatBoost if CV improves

## Ship

Entry for [Haggle Hour Detective](https://haggle.hackclub.com/competitions/hour-detective/). The runner executes `predict.py` on 20 public projects and then on 500 hidden projects, with no internet, a 10-minute limit, 2 GB of memory, and CPU only.
