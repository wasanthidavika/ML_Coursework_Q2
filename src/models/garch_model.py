"""
4. Volatility Modeling using GARCH
------------------------------------
Fits a GARCH(1,1) model to WTI daily log-returns to model conditional
heteroscedasticity / volatility clustering, forecasts volatility over the
test horizon, and compares it against realized (actual) volatility.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model

from config import PROCESSED_CSV_PATH, TARGET_COLUMN, TEST_SIZE, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from utils import all_metrics


def load_returns():
    df = pd.read_csv(PROCESSED_CSV_PATH, index_col=0, parse_dates=True)
    # Clip to a small positive floor before taking logs: the raw series
    # contains the genuine April-2020 negative-price event, which is
    # undefined under a log-return transform.
    price = df[TARGET_COLUMN].clip(lower=0.01)
    returns = 100 * np.log(price).diff().dropna()   # scaled to % for numerical stability
    return returns


def plot_acf_squared_returns(returns: pd.Series):
    from statsmodels.graphics.tsaplots import plot_acf
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(returns, lags=40, ax=axes[0])
    axes[0].set_title("ACF of returns")
    plot_acf(returns ** 2, lags=40, ax=axes[1])
    axes[1].set_title("ACF of squared returns\n(evidence of volatility clustering)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/09_returns_acf.png", dpi=120)
    plt.close()


def run():
    returns = load_returns()
    plot_acf_squared_returns(returns)

    train = returns.iloc[:-TEST_SIZE]
    test = returns.iloc[-TEST_SIZE:]

    print("Fitting GARCH(1,1) on training returns...")
    am = arch_model(train, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
    res = am.fit(disp="off")
    print(res.summary())

    # Rolling one-step-ahead volatility forecast through the test window,
    # re-estimating the model periodically (every 10 steps, for speed) —
    # standard rolling-origin evaluation.
    rolling_history = train.copy()
    forecast_vol = []
    res_i = res
    for i in range(len(test)):
        if i % 10 == 0:
            am_i = arch_model(rolling_history, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
            res_i = am_i.fit(disp="off")
        f = res_i.forecast(horizon=1, reindex=False)
        forecast_vol.append(np.sqrt(f.variance.values[-1, 0]))
        rolling_history = pd.concat([rolling_history, test.iloc[[i]]])

    forecast_vol = np.array(forecast_vol)
    realized_vol = test.rolling(5, min_periods=2).std().bfill().values  # short realized-vol proxy

    metrics = all_metrics(realized_vol, forecast_vol)
    print("GARCH volatility forecast vs realized (5d rolling std) metrics:", metrics)

    # 30-day-ahead pure volatility forecast from the final fitted model
    horizon_forecast = res.forecast(horizon=30, reindex=False)
    horizon_vol = np.sqrt(horizon_forecast.variance.values[-1])

    with open(f"{METRICS_DIR}/garch_metrics.json", "w") as f:
        json.dump({
            "params": res.params.to_dict(),
            "test_metrics_vs_realized_vol": metrics,
            "30day_ahead_volatility_forecast_pct": horizon_vol.tolist(),
        }, f, indent=2, default=str)

    pd.DataFrame({
        "date": test.index, "return_pct": test.values,
        "forecast_vol_pct": forecast_vol, "realized_vol_5d_pct": realized_vol,
    }).to_csv(f"{MODELS_DIR}/garch_test_predictions.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(test.index, test.values, linewidth=0.6, color="steelblue")
    axes[0].set_title("Daily Log-Returns (%) — Test Window")
    axes[1].plot(test.index, forecast_vol, label="GARCH(1,1) forecast volatility")
    axes[1].plot(test.index, realized_vol, label="Realized volatility (5d rolling std)", alpha=0.7)
    axes[1].set_title("Forecast vs Realized Volatility")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/10_garch_volatility_forecast.png", dpi=120)
    plt.close()

    return metrics, res


if __name__ == "__main__":
    run()
