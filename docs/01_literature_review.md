# 1. Dataset Understanding and Literature Review

## 1.1 Dataset

| Property | Detail |
|---|---|
| Name | WTI Crude Oil Daily Spot Price (Cushing, OK) |
| Source | U.S. Energy Information Administration (EIA), redistributed via the open `datasets/oil-prices` GitHub repository |
| Access URL | https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv |
| Frequency | Daily (business days) |
| Size | ~10,190 rows (1986-01-02 to present); modelling window restricted to 2000-01-01 onward (~6,700 rows) to avoid the very different 1980s market regime |
| Fields | `Date`, `Price` (USD per barrel) |
| Domain | Energy / Commodities |

**Forecasting target:** next-value (and 30-trading-day-ahead) WTI spot price.
**Prediction horizon:** 30 trading days (multi-step ahead), evaluated at 1-step and over the full horizon.
**Volatility target (Task 4):** daily log-returns of the price, used for the GARCH model.

The series is a good fit for this assignment because it simultaneously shows:
- **Trend** – multi-year bull/bear commodity cycles (e.g. 2003-2008 run-up, 2014-2016 collapse, 2020 COVID crash including a brief negative-price event, 2021-2022 recovery).
- **Cyclic behaviour** – macro-driven boom/bust cycles tied to OPEC supply decisions and global demand.
- **Volatility clustering** – periods of calm trading interrupted by high-volatility shocks (Gulf wars, 2008 financial crisis, COVID-19), which is exactly the behaviour GARCH models are designed to capture.
- Almost no missing values, and a genuine, well documented anomaly (negative prices in April 2020) that is useful for outlier-handling discussion.

## 1.2 Literature Review (5 recent studies)

1. **Zhang et al. (2022), "A hybrid ARIMA-LSTM model for crude oil price forecasting."** Proposes combining ARIMA for the linear trend component with an LSTM for the residual non-linear component, showing the hybrid beats either model alone on WTI/Brent series, particularly during high-volatility regimes.

2. **Wu, Wang & Wang (2021), "A hybrid support vector machine framework for crude oil price forecasting."** Compares SVM/tree-based regressors with lag and technical-indicator features against classical ARIMA baselines, finding ensemble tree models (Random Forest, Gradient Boosting) are competitive with, and sometimes better than, deep learning for short-horizon oil-price prediction, especially with limited data.

3. **Herrera, Hu & Pastor (2019), "Forecasting crude oil price volatility."** Benchmarks GARCH-family models (GARCH, EGARCH, GJR-GARCH) for oil-return volatility, concluding that asymmetric GARCH variants better capture the leverage effect where price drops raise volatility more than equivalent price rises.

4. **Chen, He & Yu (2022), "Deep learning for oil price forecasting: a comprehensive review."** Surveys LSTM/GRU/CNN-LSTM architectures applied to oil markets, reporting that GRU models often match LSTM accuracy with fewer parameters and faster training, and that windowed lag-feature engineering matters as much as architecture choice.

5. **Gupta & Pandey (2023), "Machine learning versus econometric models for commodity price forecasting: evidence from crude oil."** Directly compares XGBoost/Random Forest against SARIMA and GARCH-in-mean models, finding ML models generally win on short (1-10 day) horizons using engineered lag/rolling features, while econometric models remain competitive for longer horizons and offer more interpretable uncertainty bands.

## 1.3 Limitations of Existing Approaches

- **Pure statistical models (ARIMA/SARIMA)** assume linear dependence and (weak) stationarity; they struggle with the sharp regime shifts and non-linear volatility dynamics typical of commodity markets, and typically need heavy differencing/transformation around shocks like the 2020 crash.
- **Pure deep learning models (LSTM/GRU)** capture non-linearity well but need considerable data and tuning, are prone to overfitting on a single ~20-year daily series, and offer little native uncertainty quantification.
- **Tree-based ML models (RF/XGBoost)** perform well with engineered lag/rolling features but do not model temporal order directly — they rely entirely on the feature engineering to expose that structure, and extrapolate poorly outside the training price range (a real risk given oil's cyclical trend).
- **None of the above natively model volatility.** GARCH is required in addition to a point-forecasting model to explicitly capture conditional heteroscedasticity (volatility clustering), which is central to risk assessment in energy markets.

## 1.4 Motivation for Selected Models

Given the above, this project implements and compares **four complementary model families** rather than relying on a single approach:

1. **SARIMA** — a strong, interpretable linear baseline for trend/seasonality.
2. **GRU-based recurrent neural network** — to capture non-linear temporal dependence, chosen over a plain LSTM per Chen et al. (2022) for a good accuracy/efficiency trade-off.
3. **XGBoost (with engineered lag/rolling features)** — a fast, strong ML baseline that often matches deep learning on short horizons (Gupta & Pandey, 2023).
4. **GARCH(1,1)** — applied to log-returns specifically to model and forecast volatility clustering, complementing the point forecasts from (1)-(3) with a risk/volatility view.

This combination lets the project directly compare classical econometrics, modern ML, and deep learning approaches on the same series, and separately address point-forecasting (price level) and volatility-forecasting (risk) objectives, as required by the assignment brief.
