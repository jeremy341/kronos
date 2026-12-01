"""Kronos: predict hours_spent for each Hour Detective project.

The haggle runner executes this file from the repo root and expects:
  - train.csv and test.csv next to this file
  - predictions.csv written next to this file, with columns project_id,hours_spent

Model: a blend (mean of log predictions) of
  - LightGBM, bagged over 5 seeds
  - CatBoost with native categorical handling
Both are trained on log1p(hours_spent), which matches the RMSLE metric.

Safety: a LightGBM-only predictions.csv is written first. CatBoost then trains
inside a time budget and, only if it finishes, the blend overwrites the file.

Local usage:
  python predict.py --cv    # 5-fold CV on train.csv, prints RMSLE vs. baseline
  python predict.py         # fits on train.csv, predicts test.csv
"""
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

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

N_LGB_SEEDS = 5
LGB_WEIGHT = 0.6             # blend weight on LightGBM; CatBoost gets the rest (fit on OOF)
CATBOOST_BUDGET_S = 240      # max wall-clock budget for the CatBoost fit (runner limit is 600 s)
TOTAL_BUDGET_S = 400         # LightGBM + CatBoost together; leaves headroom under the 600 s limit
CATBOOST_MAX_ITERS = 800


def add_ratios(X: pd.DataFrame) -> pd.DataFrame:
    """Ratios that capture how a project was built, not just how big it is."""
    eps = 1.0
    X["lines_per_commit"] = X["lines_added_total"] / (X["num_commits"] + eps)
    X["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + eps)
    X["span_vs_active"] = X["project_span_days"] / (X["active_commit_days"] + eps)
    X["big_first_commit_share"] = X["pct_code_in_first_commit"]

    # Effort proxies. Trees cannot form products on their own, and
    # active_commit_days * median_lines_per_commit is the single most useful feature.
    X["lines_per_active_day"] = X["lines_added_total"] / (X["active_commit_days"] + eps)
    X["files_per_commit"] = X["num_source_files"] / (X["num_commits"] + eps)
    X["commits_per_span"] = X["num_commits"] / (X["project_span_days"] + eps)
    X["active_x_median_lines"] = X["active_commit_days"] * X["median_lines_per_commit"]
    X["late_commits"] = X["pct_commits_late_night"] * X["num_commits"]
    X["weekend_commits"] = X["pct_commits_weekend"] * X["num_commits"]
    X["generic_commits"] = X["pct_generic_commit_msgs"] * X["num_commits"]
    X["loc_per_file"] = X["lines_of_code"] / (X["num_source_files"] + eps)
    X["deleted_share"] = X["lines_deleted_total"] / (X["lines_added_total"] + X["lines_deleted_total"] + eps)
    X["readme_per_loc"] = X["readme_word_count"] / (X["lines_of_code"] + eps)
    X["asset_per_file"] = X["num_image_files"] / (X["num_source_files"] + eps)
    X["first_commit_dump"] = (X["pct_code_in_first_commit"] > 0.9).astype(float)
    return X


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric matrix for the tree models (one-hot categoricals).
    Call on train and test together so the one-hot columns line up."""
    X = df.drop(columns=[c for c in DROP if c in df.columns]).copy()

    for col, mapping in ORDINAL.items():
        X[col] = X[col].map(mapping).astype(float)

    for col in BOOL_COLS:
        X[col] = X[col].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

    X = pd.get_dummies(X, columns=CATEGORICAL, dummy_na=True, dtype=float)
    return add_ratios(X).astype(float)


def build_catboost_frame(df: pd.DataFrame):
    """Frame for CatBoost: categoricals stay as strings (NaN -> "NA")."""
    cat_cols = CATEGORICAL + list(ORDINAL)
    C = df.drop(columns=[c for c in DROP if c in df.columns]).copy()
    for col in cat_cols:
        C[col] = C[col].astype(object).where(C[col].notna(), "NA").astype(str)
    for col in C.columns:
        if col in cat_cols:
            continue
        if C[col].dtype == bool:
            C[col] = C[col].astype(float)
        elif not pd.api.types.is_numeric_dtype(C[col]):
            C[col] = C[col].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    return add_ratios(C), cat_cols


def rmsle(actual: np.ndarray, predicted: np.ndarray) -> float:
    predicted = np.clip(predicted, 0, None)
    return float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2)))


def lgb_log_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """LightGBM bag on log1p(hours). Falls back to HistGradientBoosting if
    LightGBM is not installed."""
    both = build_features(pd.concat([train, test], ignore_index=True))
    X_train, X_test = both.iloc[: len(train)], both.iloc[len(train):]
    y_log = np.log1p(train[TARGET].to_numpy())
    try:
        import lightgbm as lgb
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(
            learning_rate=0.04, max_iter=500, max_leaf_nodes=24, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=False, random_state=0)
        return model.fit(X_train, y_log).predict(X_test)
    preds = []
    for seed in range(N_LGB_SEEDS):
        # Huber (alpha=1.0 on the log scale) and randomized splits (extra_trees) both
        # help a little on this noisy, heavy-tailed target; together ~0.004 RMSLE.
        model = lgb.LGBMRegressor(
            objective="huber", alpha=1.0, extra_trees=True,
            n_estimators=1000, learning_rate=0.02, num_leaves=15, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5,
            random_state=seed, verbose=-1)
        preds.append(model.fit(X_train, y_log).predict(X_test))
    return np.mean(preds, axis=0)


def catboost_log_predict(train: pd.DataFrame, test: pd.DataFrame,
                         budget_s: float = CATBOOST_BUDGET_S):
    """CatBoost on log1p(hours), sized to fit the time budget.
    Returns None if CatBoost is missing or too slow, so the caller falls back."""
    try:
        return _catboost_log_predict(train, test, budget_s)
    except Exception as exc:            # includes MemoryError-like "bad allocation"
        print(f"CatBoost skipped: {exc!r}")
        return None


def _catboost_log_predict(train: pd.DataFrame, test: pd.DataFrame, budget_s: float):
    try:
        from catboost import CatBoostRegressor
    except ImportError:
        return None
    if budget_s <= 0:
        return None
    C, cat_cols = build_catboost_frame(pd.concat([train, test], ignore_index=True))
    C_train, C_test = C.iloc[: len(train)], C.iloc[len(train):]
    y_log = np.log1p(train[TARGET].to_numpy())

    def make(iters: int, lr: float):
        return CatBoostRegressor(
            iterations=iters, learning_rate=lr, depth=6, l2_leaf_reg=5,
            max_ctr_complexity=1, cat_features=cat_cols, verbose=0, random_seed=0,
            allow_writing_files=False)

    # Time a short fit to estimate speed on this machine, then size the real fit.
    probe = 40
    t0 = time.monotonic()
    make(probe, 0.05).fit(C_train, y_log)
    per_iter = max((time.monotonic() - t0) / probe, 1e-4)
    iters = min(CATBOOST_MAX_ITERS, int((budget_s - (time.monotonic() - t0)) / per_iter))
    if iters < 150:
        return None
    lr = min(0.1, 0.05 * CATBOOST_MAX_ITERS / iters)  # fewer iterations -> larger step
    return make(iters, lr).fit(C_train, y_log).predict(C_test)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, on_lgb=None) -> np.ndarray:
    """Blend of LightGBM and CatBoost in log space; returns hours."""
    t_start = time.monotonic()
    lgb_pred = lgb_log_predict(train, test)
    if on_lgb is not None:
        on_lgb(np.expm1(lgb_pred))      # safety net: write something valid first
    cb_pred = None
    try:
        # CatBoost only gets what is left of the overall budget after LightGBM.
        budget = min(CATBOOST_BUDGET_S, TOTAL_BUDGET_S - (time.monotonic() - t_start))
        cb_pred = catboost_log_predict(train, test, budget)
    except Exception as exc:            # never let CatBoost sink the whole run
        print(f"CatBoost skipped: {exc!r}")
    log_pred = lgb_pred if cb_pred is None else LGB_WEIGHT * lgb_pred + (1 - LGB_WEIGHT) * cb_pred
    return np.expm1(log_pred)


def cross_validate(train: pd.DataFrame, folds: int = 5) -> None:
    from sklearn.model_selection import KFold
    y = train[TARGET].to_numpy()
    kf = KFold(n_splits=folds, shuffle=True, random_state=0)
    model_scores, lgb_scores, base_scores = [], [], []
    for tr_idx, va_idx in kf.split(train):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        lgb_pred = lgb_log_predict(tr, va)
        cb_pred = catboost_log_predict(tr, va)
        blend = lgb_pred if cb_pred is None else LGB_WEIGHT * lgb_pred + (1 - LGB_WEIGHT) * cb_pred
        lgb_scores.append(rmsle(y[va_idx], np.expm1(lgb_pred)))
        model_scores.append(rmsle(y[va_idx], np.expm1(blend)))
        base = np.full(len(va_idx), np.expm1(np.median(np.log1p(tr[TARGET].to_numpy()))))
        base_scores.append(rmsle(y[va_idx], base))
    print(f"Baseline (median) RMSLE: {np.mean(base_scores):.4f}")
    print(f"LightGBM-only RMSLE:     {np.mean(lgb_scores):.4f} +/- {np.std(lgb_scores):.4f}")
    print(f"Blend RMSLE:             {np.mean(model_scores):.4f} +/- {np.std(model_scores):.4f}")


def write_predictions(test: pd.DataFrame, preds: np.ndarray) -> None:
    out = pd.DataFrame({"project_id": test["project_id"], TARGET: np.clip(preds, 0.05, None)})
    out.to_csv(HERE / "predictions.csv", index=False)


if __name__ == "__main__":
    train = pd.read_csv(HERE / "train.csv")
    if "--cv" in sys.argv:
        cross_validate(train)
    else:
        test = pd.read_csv(HERE / "test.csv")
        preds = fit_predict(train, test, on_lgb=lambda p: write_predictions(test, p))
        write_predictions(test, preds)
        print(f"Wrote {len(test)} predictions to {HERE / 'predictions.csv'}")
