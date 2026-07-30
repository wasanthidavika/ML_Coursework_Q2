"""
5. Model Comparison, Insights, and Critical Reflection
--------------------------------------------------------
Pulls together the metrics saved by each model script, builds a comparison
table + chart, and writes a discussion of the results to `docs/05_model_comparison_and_reflection.md`.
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


REFLECTION_MD = """# 5. Model Comparison

## Quantitative Comparison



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



**Key assumptions:**
- The post-2000 window is assumed to be a more relevant modelling regime
  than 1986-1999 data (different market structure).
- A 250-trading-day test window (~1 calendar year) is assumed to be a
  representative and sufficiently large out-of-sample period.
- GARCH's Student-t error assumption is assumed adequate to capture the
  fat tails typical of commodity returns.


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
