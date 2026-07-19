"""
1. Dataset Understanding
------------------------
Downloads (if not already present) and loads the WTI Crude Oil daily spot
price dataset, and prints a short description of the data source, frequency,
size and characteristics.

Dataset: WTI Crude Oil Daily Spot Price (Cushing, OK), USD per barrel.
Source : Data Hub / GitHub - datasets/oil-prices (originally EIA data)
URL    : https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv
Frequency: Daily (trading days only, i.e. business days excluding market holidays)
Span   : 1986-01-02 to present (~10,000+ observations)
"""

import os
import urllib.request
import pandas as pd

from config import RAW_CSV_PATH, DATA_RAW_DIR, DATE_COLUMN, TARGET_COLUMN

DATA_URL = "https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv"


def download_raw_data(force: bool = False) -> str:
    """Download the raw CSV from GitHub if it isn't already cached locally."""
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    if force or not os.path.exists(RAW_CSV_PATH):
        print(f"Downloading dataset from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, RAW_CSV_PATH)
        print(f"Saved to {RAW_CSV_PATH}")
    else:
        print(f"Raw data already present at {RAW_CSV_PATH}")
    return RAW_CSV_PATH


def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV into a clean DataFrame indexed by Date."""
    path = download_raw_data()
    df = pd.read_csv(path)
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])
    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
    df = df.set_index(DATE_COLUMN)
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    return df


def describe_dataset(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("DATASET UNDERSTANDING")
    print("=" * 70)
    print(f"Source            : U.S. EIA WTI Crude Oil daily spot price (Cushing, OK)")
    print(f"Access URL        : {DATA_URL}")
    print(f"Frequency         : Daily (business days)")
    print(f"Number of records : {len(df):,}")
    print(f"Date range        : {df.index.min().date()}  to  {df.index.max().date()}")
    print(f"Target variable   : '{TARGET_COLUMN}' (USD per barrel)")
    print(f"Missing values    : {df[TARGET_COLUMN].isna().sum()}")
    print(f"Min / Mean / Max  : {df[TARGET_COLUMN].min():.2f} / "
          f"{df[TARGET_COLUMN].mean():.2f} / {df[TARGET_COLUMN].max():.2f}")
    print()
    print("Forecasting target : next-day (and next 30-day horizon) WTI closing")
    print("                     spot price, plus daily log-returns for the")
    print("                     GARCH volatility model.")
    print("Prediction horizon : 30 trading days ahead (multi-step).")
    print("=" * 70)


if __name__ == "__main__":
    data = load_raw_data()
    describe_dataset(data)
