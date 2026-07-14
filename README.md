# Macroeconomic Forecasting: VAR vs. Machine Learning

Forecasting GDP growth, inflation, and unemployment — the macro "holy trinity" — using the official US macroeconomic dataset (1959Q1–2009Q3) from `statsmodels`, comparing a classical Vector Autoregression model against a Random Forest, with the test window deliberately chosen to include the 2008 financial crisis.

## Setup

Real GDP is converted to a log-difference growth rate; inflation and unemployment are used as provided. The last 20 quarters (2004Q4–2009Q3) are held out as a test set — meaning both models have to forecast straight through the Global Financial Crisis using only what they learned from pre-2008 data.

## Stationarity testing

Before fitting a VAR model, each series is checked with an Augmented Dickey-Fuller test, since fitting VAR on non-stationary data produces spurious, unstable results. GDP growth and inflation pass as stationary; unemployment does not (p ≈ 0.11), which lines up with the well-known tendency of unemployment to move in slow, persistent cycles rather than around a fixed mean — a real limitation for a model that assumes stationarity.

## Model 1 — Vector Autoregression

Lag order is selected via information criteria (AIC/BIC) up to a maximum of 12 lags, rather than picked arbitrarily — too few lags drop real dynamics, too many overfit and blow up out-of-sample error. The fitted VAR(3) model forecasts all 20 test quarters at once from the end of the training window.

## Model 2 — Random Forest (recursive forecasting)

Since Random Forest is a single-output regressor, three separate models are trained — one each for GDP growth, inflation, and unemployment — using lagged features matching the VAR's lag order (p=3). Forecasting the 20-quarter horizon is done **recursively**: predict one step ahead, feed that prediction back in as the newest lag, drop the oldest one, and repeat. This keeps the comparison with VAR fair, since VAR is doing essentially the same thing internally.

## Results

| Model | MAE (Inflation, %) |
|---|---|
| Vector Autoregression | 2.70 |
| Random Forest (recursive) | 2.86 |

VAR comes out slightly ahead here — a result that says more about the shape of the test period than about which method is generally better.

## What actually happened

Neither model saw the 2008 crash coming, and there's a clear reason why: both were trained only on data through 2004, and the Global Financial Crisis was a genuine structural break — a systemic shock with no precedent in the lagged values either model had access to. No amount of tuning fixes that; the information simply wasn't in the training data.

The bigger pattern is what happens over a 20-quarter recursive horizon: both models flatten out toward their historical average rather than tracking the actual collapse. In recursive forecasting, each step's error feeds into the next step's input, so small mistakes compound quickly over a 5-year horizon and both models effectively give up on their more interesting short-term dynamics. VAR edges out Random Forest specifically because it does *smooth linear mean reversion*, while Random Forest — being tree-based — literally cannot extrapolate beyond the range of values it saw in training. Once the recursive predictions drift outside that training range, the trees have nothing meaningful left to say and default to their nearest known values.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook macroeconomic_forecasting_var_vs_ml.ipynb
```

The dataset loads directly from `statsmodels.datasets.macrodata` — no external download needed.

## Stack

pandas, numpy, statsmodels, scikit-learn, matplotlib, seaborn
