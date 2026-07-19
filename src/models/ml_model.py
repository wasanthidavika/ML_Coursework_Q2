"""
3b. Machine-Learning Forecasting (Random Forest & XGBoost)
------------------------------------------------------------
Uses the lag / rolling-statistic / seasonal features engineered in
eda_preprocessing.py to train tree-based regressors, with a time-series-
aware hyperparameter search (no shuffling / no leakage) via
TimeSeriesSplit + RandomizedSearchCV.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from xgboost import XGBRegressor

from config import FEATURED_CSV_PATH, TARGET_COLUMN, TEST_SIZE, VAL_SIZE, FIGURES_DIR, METRICS_DIR, MODELS_DIR, RANDOM_STATE
from utils import chronological_split, all_metrics


FEATURE_COLS = None  # set at runtime (all engineered columns except target/raw price fields)


def load_features():
    df = pd.read_csv(FEATURED_CSV_PATH, index_col=0, parse_dates=True)
    feature_cols = [c for c in df.columns if c not in [TARGET_COLUMN, "log_price"]]
    X = df[feature_cols]
    y = df[TARGET_COLUMN]
    return X, y, feature_cols


def tune_and_fit(model, param_dist, X_train, y_train, n_iter=15):
    tscv = TimeSeriesSplit(n_splits=4)
    search = RandomizedSearchCV(
        model, param_dist, n_iter=n_iter, cv=tscv,
        scoring="neg_mean_absolute_error", random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Best params for {model.__class__.__name__}: {search.best_params_}")
    return search.best_estimator_, search.best_params_


def run():
    X, y, feature_cols = load_features()
    X_trainval, X_val, X_test = chronological_split(X, TEST_SIZE, VAL_SIZE)
    y_trainval, y_val, y_test = chronological_split(y.to_frame(TARGET_COLUMN), TEST_SIZE, VAL_SIZE)
    y_trainval, y_val, y_test = y_trainval[TARGET_COLUMN], y_val[TARGET_COLUMN], y_test[TARGET_COLUMN]

    X_train_full = pd.concat([X_trainval, X_val])
    y_train_full = pd.concat([y_trainval, y_val])

    results = {}

    # --- Random Forest ---
    rf_params = {
        "n_estimators": [200, 400, 600],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", "log2", None],
    }
    rf_best, rf_bp = tune_and_fit(
        RandomForestRegressor(random_state=RANDOM_STATE), rf_params, X_train_full, y_train_full
    )
    rf_preds = rf_best.predict(X_test)
    results["RandomForest"] = {"params": rf_bp, "metrics": all_metrics(y_test.values, rf_preds)}

    # --- XGBoost ---
    xgb_params = {
        "n_estimators": [200, 400, 600],
        "max_depth": [3, 4, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    xgb_best, xgb_bp = tune_and_fit(
        XGBRegressor(random_state=RANDOM_STATE, objective="reg:squarederror"),
        xgb_params, X_train_full, y_train_full,
    )
    xgb_preds = xgb_best.predict(X_test)
    results["XGBoost"] = {"params": xgb_bp, "metrics": all_metrics(y_test.values, xgb_preds)}

    print("ML model test metrics:")
    for name, r in results.items():
        print(f"  {name}: {r['metrics']}")

    with open(f"{METRICS_DIR}/ml_models_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    pd.DataFrame({
        "date": X_test.index,
        "actual": y_test.values,
        "rf_pred": rf_preds,
        "xgb_pred": xgb_preds,
    }).to_csv(f"{MODELS_DIR}/ml_test_predictions.csv", index=False)

    # Feature importance (XGBoost) — useful for section 5 discussion
    importances = pd.Series(xgb_best.feature_importances_, index=feature_cols).sort_values(ascending=False)
    importances.to_csv(f"{METRICS_DIR}/xgb_feature_importance.csv")

    plt.figure(figsize=(12, 5))
    plt.plot(X_test.index, y_test.values, label="Actual")
    plt.plot(X_test.index, rf_preds, label="Random Forest", alpha=0.8)
    plt.plot(X_test.index, xgb_preds, label="XGBoost", alpha=0.8)
    plt.title("Random Forest vs XGBoost — Test Set Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/06_ml_models_forecast.png", dpi=120)
    plt.close()

    plt.figure(figsize=(8, 6))
    importances.head(15).sort_values().plot(kind="barh")
    plt.title("XGBoost — Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/07_xgb_feature_importance.png", dpi=120)
    plt.close()

    return results


if __name__ == "__main__":
    run()
