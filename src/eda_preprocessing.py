"""
2. Time Series Exploration and Preprocessing
---------------------------------------------
- Visualizes and decomposes the series (trend / seasonality / residual)
- Detects & handles missing values, outliers and the known 2020 negative-
  price anomaly
- Creates lag features, rolling statistics and seasonal indicators
- Runs an Augmented Dickey-Fuller (ADF) stationarity test on price and
  on log-returns
- Saves a cleaned, feature-engineered dataset to data/processed/
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from config import (
    FIGURES_DIR, PROCESSED_CSV_PATH, FEATURED_CSV_PATH,
    TARGET_COLUMN, START_DATE,
)
from data_loader import load_raw_data

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_series(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df.index >= START_DATE]

    # Reindex to a full business-day calendar so gaps (holidays) are explicit,
    # then forward-fill short gaps (standard practice for daily market data).
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="B")
    df = df.reindex(full_idx)
    df.index.name = "Date"

    n_missing_before = df[TARGET_COLUMN].isna().sum()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].ffill()
    n_missing_after = df[TARGET_COLUMN].isna().sum()
    print(f"Missing values filled (forward-fill): {n_missing_before} -> {n_missing_after}")

    # Outlier detection via rolling z-score (does NOT remove the real
    # April-2020 negative-price shock, which is a genuine market event, but
    # flags it for reporting).
    roll_mean = df[TARGET_COLUMN].rolling(30, min_periods=5).mean()
    roll_std = df[TARGET_COLUMN].rolling(30, min_periods=5).std()
    z = (df[TARGET_COLUMN] - roll_mean) / roll_std
    outliers = df.index[np.abs(z) > 4]
    print(f"Flagged {len(outliers)} statistical outliers (|z|>4), e.g.:")
    print(list(outliers[:5]))

    return df


# ---------------------------------------------------------------------------
# Visualization & decomposition
# ---------------------------------------------------------------------------
def plot_raw_series(df: pd.DataFrame):
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df[TARGET_COLUMN], linewidth=0.8)
    plt.title("WTI Crude Oil Daily Spot Price (2000 - present)")
    plt.xlabel("Date")
    plt.ylabel("USD per barrel")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/01_raw_series.png", dpi=120)
    plt.close()


def plot_decomposition(df: pd.DataFrame):
    # Monthly resample for a cleaner, interpretable seasonal decomposition
    monthly = df[TARGET_COLUMN].resample("ME").mean()
    result = seasonal_decompose(monthly, model="additive", period=12)
    fig = result.plot()
    fig.set_size_inches(10, 8)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/02_decomposition.png", dpi=120)
    plt.close()
    return result


def plot_rolling_stats(df: pd.DataFrame):
    roll_mean = df[TARGET_COLUMN].rolling(60).mean()
    roll_std = df[TARGET_COLUMN].rolling(60).std()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(df.index, df[TARGET_COLUMN], label="Price", linewidth=0.7)
    axes[0].plot(df.index, roll_mean, label="60d rolling mean", color="red")
    axes[0].legend(); axes[0].set_title("Price with rolling mean (trend)")
    axes[1].plot(df.index, roll_std, color="orange")
    axes[1].set_title("60-day rolling std. dev. (volatility over time)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/03_rolling_stats.png", dpi=120)
    plt.close()


def plot_returns(df: pd.DataFrame):
    returns = np.log(df[TARGET_COLUMN].clip(lower=0.01)).diff().dropna()
    plt.figure(figsize=(12, 4))
    plt.plot(returns.index, returns.values, linewidth=0.5, color="darkgreen")
    plt.title("Daily Log-Returns (visual evidence of volatility clustering)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/04_log_returns.png", dpi=120)
    plt.close()
    return returns


# ---------------------------------------------------------------------------
# Stationarity
# ---------------------------------------------------------------------------
def adf_test(series: pd.Series, name: str) -> dict:
    series = series.dropna()
    result = adfuller(series, autolag="AIC")
    out = {
        "series": name,
        "adf_statistic": result[0],
        "p_value": result[1],
        "n_lags": result[2],
        "n_obs": result[3],
        "is_stationary_5pct": result[1] < 0.05,
    }
    print(f"ADF test on {name}: stat={out['adf_statistic']:.3f}, "
          f"p-value={out['p_value']:.4f}, stationary(5%)={out['is_stationary_5pct']}")
    return out


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    feat["log_price"] = np.log(feat[TARGET_COLUMN].clip(lower=0.01))
    feat["log_return"] = feat["log_price"].diff()

    # Lag features
    for lag in [1, 2, 3, 5, 10, 20, 30]:
        feat[f"lag_{lag}"] = feat[TARGET_COLUMN].shift(lag)

    # Rolling statistics
    for window in [5, 10, 20, 30]:
        feat[f"roll_mean_{window}"] = feat[TARGET_COLUMN].shift(1).rolling(window).mean()
        feat[f"roll_std_{window}"] = feat[TARGET_COLUMN].shift(1).rolling(window).std()

    # Momentum / seasonal indicators
    feat["momentum_10"] = feat[TARGET_COLUMN].shift(1) - feat[TARGET_COLUMN].shift(11)
    feat["day_of_week"] = feat.index.dayofweek
    feat["month"] = feat.index.month
    feat["quarter"] = feat.index.quarter

    feat = feat.dropna()
    return feat


def main():
    df = load_raw_data()
    df = clean_series(df)

    plot_raw_series(df)
    plot_decomposition(df)
    plot_rolling_stats(df)
    returns = plot_returns(df)

    adf_results = [
        adf_test(df[TARGET_COLUMN], "price (level)"),
        adf_test(df[TARGET_COLUMN].diff(), "price (1st difference)"),
        adf_test(returns, "log-returns"),
    ]
    pd.DataFrame(adf_results).to_csv(f"{PROCESSED_CSV_PATH.replace('.csv', '_adf_results.csv')}", index=False)

    df.to_csv(PROCESSED_CSV_PATH)
    print(f"Cleaned series saved to {PROCESSED_CSV_PATH}")

    featured = engineer_features(df)
    featured.to_csv(FEATURED_CSV_PATH)
    print(f"Feature-engineered dataset saved to {FEATURED_CSV_PATH}  shape={featured.shape}")


if __name__ == "__main__":
    main()
