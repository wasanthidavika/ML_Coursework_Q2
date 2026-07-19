"""
Central configuration: paths, constants, and shared settings used across
every stage of the pipeline (data, EDA, models, evaluation).
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")

RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

RAW_CSV_PATH = os.path.join(DATA_RAW_DIR, "wti_daily.csv")
PROCESSED_CSV_PATH = os.path.join(DATA_PROCESSED_DIR, "wti_processed.csv")
FEATURED_CSV_PATH = os.path.join(DATA_PROCESSED_DIR, "wti_features.csv")

# ---------------------------------------------------------------------------
# Dataset description
# ---------------------------------------------------------------------------
# Source: "Oil Prices" dataset, Data Hub / GitHub (datasets/oil-prices),
#         originally sourced from the U.S. Energy Information Administration
#         (EIA) - Cushing, OK WTI Spot Price FOB, daily, in USD per barrel.
# URL used for download:
#   https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv
TARGET_COLUMN = "Price"
DATE_COLUMN = "Date"

# ---------------------------------------------------------------------------
# Forecasting settings
# ---------------------------------------------------------------------------
FORECAST_HORIZON = 30          # predict next 30 trading days
TEST_SIZE = 250                 # ~ 1 trading year held out for testing
VAL_SIZE = 250                  # ~ 1 trading year held out for validation
LOOK_BACK = 30                  # window size for ML / LSTM / GRU models
RANDOM_STATE = 42

# Only use data from this date onward (earlier years had very different
# market regimes / structural breaks e.g. 1986 price collapse); keeping the
# post-2000 period gives a cleaner, more relevant modelling window while
# still leaving 6000+ daily observations.
START_DATE = "2000-01-01"

os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
