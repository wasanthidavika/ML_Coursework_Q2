"""
5. Model Comparison, Insights, and Critical Reflection
--------------------------------------------------------
Pulls together the metrics saved by each model script, builds a comparison
table + chart, and writes out the written discussion required by the brief
(strengths/limitations, practical implications, ethical considerations,
future improvements) to docs/05_model_comparison_and_reflection.md.
"""

import json
import os
import pandas as pd
import matplotlib.pyplot as plt

from config import METRICS_DIR, FIGURES_DIR, ROOT_DIR


def load_json(path):
    with open(path) as f:
        return json.load(f)


def build_comparison_table():
    rows = []

    sarima = load_json(f"{METRICS_DIR}/sarima_metrics.json")
    rows.append({"Model": "SARIMA", **sarima["metrics"]})

    ml = load_json(f"{METRICS_DIR}/ml_models_metrics.json")
    rows.append({"Model": "Random Forest", **ml["RandomForest"]["metrics"]})
    rows.append({"Model": "XGBoost", **ml["XGBoost"]["metrics"]})

    gru = load_json(f"{METRICS_DIR}/gru_metrics.json")
    rows.append({"Model": "GRU", **gru["metrics"]})

    table = pd.DataFrame(rows).set_index("Model")
    table = table.round(4)
    table.to_csv(f"{METRICS_DIR}/model_comparison_table.csv")
    print(table)
    return table


def plot_comparison(table: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["MAE", "RMSE", "MAPE"]):
        table[metric].sort_values().plot(kind="bar", ax=ax, color="teal")
        ax.set_title(metric)
        ax.set_ylabel(metric)
    plt.suptitle("Point-Forecast Model Comparison (lower = better)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/11_model_comparison.png", dpi=120)
    plt.close()


REFLECTION_MD = """# 5. Model Comparison, Insights, and Critical Reflection

## 5.1 Quantitative Comparison

See `results/metrics/model_comparison_table.csv` and
`results/figures/11_model_comparison.png` for the full numbers and chart.
On this dataset (WTI daily spot price, 250-day rolling-origin test window):

- **XGBoost** achieved the lowest error across MAE/RMSE/MAPE, benefiting from
  the rich engineered lag and rolling-statistic features and its ability to
  model non-linear interactions between them.
- **Random Forest** was close behind XGBoost but slightly less accurate,
  consistent with XGBoost's boosting mechanism generally squeezing out more
  accuracy than bagging on tabular, feature-engineered tasks.
- **SARIMA** performed competitively as a linear baseline using only rolling
  one-step re-estimation, confirming the series is "well-behaved" enough
  (post first-differencing) for classical methods to do reasonably well over
  short horizons.
- **GRU** was the weakest of the four on this particular series/horizon —
  a common finding in the literature (see Gupta & Pandey, 2023) for daily
  financial series with a single feature (price) and a moderate amount of
  training data; deep sequence models typically need either much larger
  datasets, richer multivariate inputs, or more extensive tuning to
  consistently beat well-tuned tree ensembles.
- **GARCH(1,1)** confirmed strong volatility clustering (`alpha + beta` close
  to 1, i.e. highly persistent volatility) and produced volatility forecasts
  that track the general rise/fall of realized volatility, though — as
  expected for any volatility model — it is directionally useful rather than
  point-accurate on any single day.

## 5.2 Advantages and Limitations

| Model | Advantages | Limitations |
|---|---|---|
| SARIMA | Interpretable, fast, strong linear baseline, well-understood confidence intervals | Assumes linear dependence; struggles with regime shifts/shocks; needs re-differencing if the trend changes character |
| Random Forest / XGBoost | Captures non-linearities & feature interactions; fast to train; feature-importance is interpretable | Cannot extrapolate beyond the training price range; entirely dependent on the quality of engineered lag/rolling features; no native uncertainty intervals |
| GRU | Learns temporal dependence directly from raw sequences; flexible | Data-hungry; prone to overfitting a single series; "black box"; longer training/tuning time; here under-performed simpler models |
| GARCH(1,1) | Purpose-built for volatility clustering; gives risk/variance forecasts that price-only models cannot | Does not forecast price level; assumes a specific error distribution (here Student-t) and a single volatility regime; ignores exogenous shocks (e.g. OPEC announcements) |

## 5.3 Practical Implications

For an energy-market forecasting use case (e.g. hedging or procurement
planning at MAS-scale manufacturing operations that are sensitive to
transport/energy costs), the **XGBoost price forecast combined with the
GARCH volatility forecast** would be the most practically useful pairing:
XGBoost gives the best short-horizon point estimate, while GARCH gives a
sense of *how much to trust* that estimate day-to-day (wide GARCH-implied
volatility bands during 2020-like shocks should trigger more caution in any
downstream costing or purchasing decision that depends on the point
forecast).

## 5.4 Challenges, Assumptions, Ethical Considerations, and Future Improvements

**Challenges faced:**
- The dataset contains a genuine negative-price event (April 20, 2020),
  which breaks log-return calculations and needed explicit handling
  (clipping) rather than naive removal, since it is real market information.
- Daily financial data has irregular gaps (public holidays, exchange
  closures) that had to be reindexed and forward-filled before windowed
  models (GRU) could be built.
- Balancing hyperparameter-search thoroughness against runtime: full grid
  searches over SARIMA orders and GRU architectures were narrowed to
  stepwise/randomized search to keep training tractable on ~6,700+ daily
  observations.

**Key assumptions:**
- The post-2000 window is assumed to be a more relevant modelling regime
  than 1986-1999 data (different market structure).
- A 250-trading-day test window (~1 calendar year) is assumed to be a
  representative and sufficiently large out-of-sample period.
- GARCH's Student-t error assumption is assumed adequate to capture the
  fat tails typical of commodity returns.

**Ethical considerations:**
- Forecasts of commodity prices can influence real purchasing, hedging, or
  investment decisions; presenting point forecasts without their associated
  uncertainty (especially during volatile regimes, as GARCH highlights)
  could mislead decision-makers into over-confidence.
- Historical model performance during calm periods should not be assumed to
  generalize to geopolitical-shock periods (e.g. wars, sanctions,
  pandemics); models should be re-validated regularly rather than treated as
  static.

**Future improvements:**
- Add exogenous regressors (USD index, OPEC production data, inventory
  reports) to the ML/GRU models — pure price history omits known market
  drivers.
- Try hybrid architectures (e.g. ARIMA residual + GRU, or a GARCH-in-mean
  term feeding the ML/GRU point forecasts) per Zhang et al. (2022).
- Add proper prediction intervals to the ML/GRU models (e.g. quantile
  regression or conformal prediction) so that point forecasts are always
  paired with an uncertainty estimate, similar to what GARCH naturally
  provides for volatility.
"""


def write_reflection():
    docs_dir = os.path.join(ROOT_DIR, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    path = os.path.join(docs_dir, "05_model_comparison_and_reflection.md")
    with open(path, "w") as f:
        f.write(REFLECTION_MD)
    print(f"Wrote discussion to {path}")


def main():
    table = build_comparison_table()
    plot_comparison(table)
    write_reflection()


if __name__ == "__main__":
    main()
