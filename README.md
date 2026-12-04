# Time Series Forecasting of Tesla Stock Price (ARIMA & SARIMA)

Forecasting Tesla's daily closing price with classical time-series models, and testing honestly whether they beat a naive "tomorrow = today" forecast.

## Dataset

- `TESLA.CSV`: daily OHLCV data for TSLA
- **21 May 2019 to 20 May 2022**: 758 trading days (about 3 years)
- Univariate modelling on the `Close` price

## Approach

1. **EDA**: price trend, price and return distributions (fat tails), rolling volatility (volatility clustering)
2. **Decomposition** (multiplicative, 21-day period): strong trend, weak seasonality (about 2.6% of price), large noise
3. **Stationarity**: ADF test on prices (p = 0.60, non-stationary), then **first differencing** (p ≈ 0, stationary), so d = 1
4. **ACF / PACF** of the differenced series: very little autocorrelation, so low orders (p, q ≤ 2)
5. **Train / test split**: last 60 trading days held out (25 Feb – 20 May 2022)
6. **ARIMA grid search** over p, d, q ∈ {0, 1, 2} with **walk-forward (rolling one-step-ahead) validation**
7. **Naive random-walk baseline** for comparison
8. **SARIMA** with weekly seasonality (s = 5)
9. **Residual diagnostics**: ACF, Ljung-Box, Q-Q plot
10. **60-trading-day forecast** beyond the data, with a 95% confidence interval

## Results

| Model | RMSE (USD) | MAE (USD) | MAPE |
|---|---|---|---|
| **ARIMA(2,0,0)** (best by grid search) | **39.44** | 30.81 | 3.48% |
| SARIMA(2,0,0)×(1,0,1,5) | 39.33 | 30.72 | 3.47% |
| Naive random walk | 39.52 | 30.79 | 3.48% |

**Key findings**
- **ARIMA(2,0,0)** was selected. Its AR coefficients sum to **0.998 ≈ 1**, so it behaves like a differenced (d = 1) model. This is consistent with the ADF result.
- SARIMA's gain (about $0.1) is negligible, so the simpler ARIMA was kept.
- All models are only marginally better than the naive forecast. Daily stock prices behave close to a **random walk** (weak-form market efficiency), and an error of about 3.5% per day is mostly irreducible noise.
- Residuals show fat tails and volatility clustering. **GARCH** is the natural next step.
- The 60-day forecast has a 95% interval that widens rapidly with the horizon, an honest picture of long-range uncertainty.

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Statsmodels (ARIMA, SARIMAX, ADF, ACF/PACF, Ljung-Box), SciPy, Scikit-learn

## Files

- `Tesla Stock Price Forecasting.ipynb`: full analysis
- `TESLA.CSV`: dataset
