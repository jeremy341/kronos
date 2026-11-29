"""Kronos: predict hours_spent for each Hour Detective project.

The haggle runner executes this file from the repo root and expects:
  - train.csv and test.csv next to this file
  - predictions.csv written next to this file, with columns project_id,hours_spent

Local usage:
  python predict.py --cv    # 5-fold CV on train.csv, prints RMSLE vs. baseline
  python predict.py         # fits on train.csv, predicts test.csv
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
MODEL_NAME = "Kronos"
TARGET = "hours_spent"
DROP = ["project_id", TARGET, "log_hours", "hours_bucket"]

# Ordinal string buckets from the dataset, mapped to rough midpoints.
ORDINAL = {
    "author_prior_projects": {"0": 0, "1-2": 1.5, "3-5": 4, "6+": 6},
    "author_account_age_years": {"<1": 0.5, "1-2": 1.5, "3-5": 4, "6+": 6},
}
CATEGORICAL = [
    "commit_cadence", "primary_language", "framework", "hosting_type", "project_category",
]
BOOL_COLS = [
    "has_custom_art", "is_mobile_responsive", "is_multiplayer", "mentions_ai_api",
    "is_clone_or_tutorial",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw rows into a numeric matrix. Call on train and test together so
    the one-hot columns line up."""
    X = df.drop(columns=[c for c in DROP if c in df.columns]).copy()

    for col, mapping in ORDINAL.items():
        X[col] = X[col].map(mapping).astype(float)

    for col in BOOL_COLS:
        X[col] = X[col].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

    X = pd.get_dummies(X, columns=CATEGORICAL, dummy_na=True, dtype=float)

    # Ratios that capture how a project was built, not just how big it is.
    eps = 1.0
    X["lines_per_commit"] = X["lines_added_total"] / (X["num_commits"] + eps)
    X["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + eps)
    X["span_vs_active"] = X["project_span_days"] / (X["active_commit_days"] + eps)
    X["big_first_commit_share"] = X["pct_code_in_first_commit"]

    return X.astype(float)


def make_model() -> HistGradientBoostingRegressor:
    """Kronos: gradient-boosted trees on log-hours."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=500,
        max_leaf_nodes=24,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )


def rmsle(actual: np.ndarray, predicted: np.ndarray) -> float:
    predicted = np.clip(predicted, 0, None)
    return float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2)))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    both = build_features(pd.concat([train, test], ignore_index=True))
    X_train = both.iloc[: len(train)]
    X_test = both.iloc[len(train):]
    # Model the log scale, which matches RMSLE.
    y_log = np.log1p(train[TARGET].to_numpy())
    model = make_model().fit(X_train, y_log)
    return np.expm1(model.predict(X_test))


def cross_validate(train: pd.DataFrame, folds: int = 5) -> None:
    y = train[TARGET].to_numpy()
    kf = KFold(n_splits=folds, shuffle=True, random_state=0)
    model_scores, base_scores = [], []
    for tr_idx, va_idx in kf.split(train):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        pred = fit_predict(tr, va)
        model_scores.append(rmsle(y[va_idx], pred))
        base = np.full(len(va_idx), np.expm1(np.median(np.log1p(tr[TARGET].to_numpy()))))
        base_scores.append(rmsle(y[va_idx], base))
    print(f"Baseline (median) RMSLE: {np.mean(base_scores):.4f}")
    print(f"Model RMSLE:             {np.mean(model_scores):.4f} +/- {np.std(model_scores):.4f}")


if __name__ == "__main__":
    train = pd.read_csv(HERE / "train.csv")
    if "--cv" in sys.argv:
        cross_validate(train)
    else:
        test = pd.read_csv(HERE / "test.csv")
        preds = fit_predict(train, test)
        out = pd.DataFrame({"project_id": test["project_id"], TARGET: preds})
        out.to_csv(HERE / "predictions.csv", index=False)
        print(f"Wrote {len(out)} predictions to {HERE / 'predictions.csv'}")
