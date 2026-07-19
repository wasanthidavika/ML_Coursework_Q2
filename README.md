# WTI Crude Oil Price Forecasting — Advanced Time Series Assignment

End-to-end forecasting project covering dataset understanding & literature
review, EDA/preprocessing, three point-forecasting models (SARIMA, GRU,
Random Forest/XGBoost), GARCH volatility modelling, and a final model
comparison with critical reflection — matching the 5-part assignment brief.

## Dataset

- **WTI Crude Oil Daily Spot Price** (Cushing, OK), USD/barrel, daily,
  1986–present (~10,190 rows; energy domain).
- Source: U.S. EIA data, redistributed via the open GitHub dataset
  `datasets/oil-prices`.
- Auto-downloaded on first run from:
  `https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv`
- No manual download needed — `src/data_loader.py` fetches it automatically
  and caches it under `data/raw/`.

## Folder structure

```
oil_price_forecasting/
├── README.md
├── requirements.txt
├── main.py                        # runs the full pipeline end-to-end
├── data/
│   ├── raw/                       # downloaded raw CSV (auto-created)
│   └── processed/                 # cleaned + feature-engineered CSVs (auto-created)
├── docs/
│   ├── 01_literature_review.md    # Task 1 write-up (dataset + lit review + motivation)
│   └── 05_model_comparison_and_reflection.md   # Task 5 write-up (auto-generated)
├── src/
│   ├── config.py                  # paths & shared settings
│   ├── utils.py                   # metrics + chronological train/val/test split
│   ├── data_loader.py             # Task 1: download & describe dataset
│   ├── eda_preprocessing.py       # Task 2: EDA, decomposition, ADF tests, feature engineering
│   ├── evaluate_compare.py        # Task 5: pulls all metrics together + comparison chart
│   └── models/
│       ├── arima_model.py         # Task 3a: SARIMA (auto-tuned via pmdarima)
│       ├── ml_model.py            # Task 3b: Random Forest + XGBoost (RandomizedSearchCV)
│       ├── dl_model.py            # Task 3c: GRU neural network (small hyperparam search)
│       └── garch_model.py         # Task 4: GARCH(1,1) volatility model
└── results/
    ├── figures/                   # all saved plots (auto-created)
    ├── metrics/                   # all saved metrics as JSON/CSV (auto-created)
    └── models/                    # saved model + test-set prediction CSVs (auto-created)
```

## How to run

```bash
pip install -r requirements.txt --break-system-packages   # or use a virtualenv
python3 main.py
```

This runs every stage in order and populates `data/`, `results/` and `docs/`.
Each script under `src/` can also be run individually (see the docstring at
the top of `main.py` for the exact commands) — useful if you want to inspect
or re-run just one part (e.g. only retrain the GRU model).

## Methodology summary

| Stage | What it does | Key file |
|---|---|---|
| 1. Dataset understanding & literature review | Downloads data, prints description, reviews 5 recent studies, justifies model choice | `src/data_loader.py`, `docs/01_literature_review.md` |
| 2. EDA & preprocessing | Decomposition, rolling stats, missing-value/outlier handling, ADF stationarity tests, lag/rolling/seasonal feature engineering | `src/eda_preprocessing.py` |
| 3. Model development | SARIMA (auto-tuned order), Random Forest & XGBoost (RandomizedSearchCV + TimeSeriesSplit), GRU (windowed sequences + small hyperparameter search) — all evaluated with MAE/RMSE/MAPE/sMAPE/R² on a held-out chronological test window | `src/models/arima_model.py`, `ml_model.py`, `dl_model.py` |
| 4. GARCH volatility modelling | GARCH(1,1) with Student-t errors on log-returns, rolling volatility forecast vs realized volatility | `src/models/garch_model.py` |
| 5. Comparison & reflection | Combines all metrics into one table/chart; written discussion of strengths, limitations, practical implications, ethics, and future work | `src/evaluate_compare.py`, `docs/05_model_comparison_and_reflection.md` |

All train/validation/test splits are **strictly chronological** (no shuffling)
to avoid look-ahead leakage, per standard time-series practice.
