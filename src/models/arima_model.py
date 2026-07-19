"""
3a. SARIMA Forecasting Model
----------------------------
Fits an auto-tuned SARIMA model (via pmdarima's stepwise search, which
performs the "hyperparameter tuning" requirement over p,d,q / P,D,Q,s) on
the WTI price series, forecasts the test window, and reports metrics.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pmdarima as pm

from config import PROCESSED_CSV_PATH, TARGET_COLUMN, TEST_SIZE, VAL_SIZE, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from utils import chronological_split, all_metrics


def load_series():
    df = pd.read_csv(PROCESSED_CSV_PATH, index_col=0, parse_dates=True)
    return df[TARGET_COLUMN]


def run():
    series = load_series()
    train_val, val, test = chronological_split(series.to_frame(), TEST_SIZE, VAL_SIZE)
    train_val = train_val[TARGET_COLUMN]
    val = val[TARGET_COLUMN]
    test = test[TARGET_COLUMN]

    # Fit on train+val history, tune order with a stepwise AIC-based search
    # (auto_arima performs the hyperparameter tuning for p,d,q and
    # seasonal P,D,Q,s automatically).
    history = pd.concat([train_val, val])

    print("Running auto_arima hyperparameter search (this may take a minute)...")
    auto_model = pm.auto_arima(
        history,
        start_p=0, start_q=0, max_p=5, max_q=5, d=None,
        seasonal=True, m=5,          # m=5: 5-trading-day (weekly) cycle
        start_P=0, start_Q=0, max_P=2, max_Q=2, D=None,
        stepwise=True, trace=False,
        error_action="ignore", suppress_warnings=True,
        information_criterion="aic",
    )
    order = auto_model.order
    seasonal_order = auto_model.seasonal_order
    print(f"Selected SARIMA order: {order}  seasonal_order: {seasonal_order}")

    # Refit final model on train+val, then rolling one-step-ahead forecast
    # through the test window (standard practice for daily financial series).
    model = auto_model  # already fit on `history`
    n_test = len(test)
    preds = []
    cur_model = model
    for i in range(n_test):
        fc = cur_model.predict(n_periods=1)
        preds.append(float(np.asarray(fc).ravel()[0]))
        # update model with the true observed value (rolling refit, cheap with pmdarima's .update)
        cur_model.update([test.iloc[i]])

    preds = np.array(preds)
    metrics = all_metrics(test.values, preds)
    print("SARIMA test metrics:", metrics)

    # 30-day-ahead pure forecast from end of test set (multi-step horizon requirement)
    horizon_forecast = cur_model.predict(n_periods=30)

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(f"{METRICS_DIR}/sarima_metrics.json", "w") as f:
        json.dump({"order": order, "seasonal_order": seasonal_order, "metrics": metrics}, f, indent=2)

    pd.DataFrame({"date": test.index, "actual": test.values, "predicted": preds}) \
        .to_csv(f"{MODELS_DIR}/sarima_test_predictions.csv", index=False)

    plt.figure(figsize=(12, 5))
    plt.plot(test.index, test.values, label="Actual")
    plt.plot(test.index, preds, label="SARIMA forecast")
    plt.title(f"SARIMA{order}x{seasonal_order} — Test Set Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/05_sarima_forecast.png", dpi=120)
    plt.close()

    return metrics, preds, test


if __name__ == "__main__":
    run()
