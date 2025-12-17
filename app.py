import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

# ---------------- 1. RAW DATA ----------------
data = {
    "year": list(range(2004, 2025)),  # 2004–2024 inclusive
    "energy": [
        3074, 3221, 3250, 3203, 3509, 3422, 3599,
        3161, 3006, 2922, 2675, 2829, 2923, 2772,
        2956, 2874, 3134, 2993, 2620, 2504, 2636
    ]
}
df = pd.DataFrame(data)
df["date"] = pd.to_datetime(df["year"].astype(str) + "-12-31")
df = df.set_index("date").sort_index()
df["growth_pct"] = df["energy"].pct_change() * 100

# ---------------- 2. HELPERS ----------------
def train_test_split(df, split_year=2018):
    train = df[df["year"] <= split_year].copy()
    test  = df[df["year"] >  split_year].copy()
    return train, test

def compute_metrics(actual, predicted):
    actual = actual.astype(float)
    predicted = predicted.astype(float)
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return mae, rmse, mape

# ---------- OLS ----------
def fit_ols(train):
    train = train.dropna(subset=["energy"]).copy()
    train["t"] = range(1, len(train) + 1)
    X = sm.add_constant(train["t"])
    y = train["energy"]
    model = sm.OLS(y, X).fit()
    return model, train

def forecast_ols_on_test(train, test, model):
    start_t = len(train)
    test = test.copy()
    test["t"] = range(start_t + 1, start_t + 1 + len(test))
    X_test = sm.add_constant(test["t"])
    preds = model.predict(X_test)
    return preds

# ---------- ARIMA ----------
def fit_arima(train, order=(1, 1, 1)):
    series = train["energy"].dropna()
    model = ARIMA(series, order=order).fit()
    return model

def forecast_arima_on_test(train, test, model):
    steps = len(test)
    fc = model.get_forecast(steps=steps)
    return fc.predicted_mean

# ---------- GARCH ----------
def fit_garch(train):
    r = train["growth_pct"].dropna()
    am = arch_model(r, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    res = am.fit(disp="off")
    return res

def forecast_garch(res, horizon):
    fc = res.forecast(horizon=horizon)
    var_fc = fc.variance.iloc[-1]
    vol_fc = np.sqrt(var_fc)
    return vol_fc

# ---------------- 3. STREAMLIT APP ----------------
st.title("Forecasting National Energy Consumption: OLS, ARIMA, GARCH")

st.sidebar.header("Settings")
split_year = st.sidebar.slider("Train up to year", 2010, 2020, 2018)
p = st.sidebar.number_input("ARIMA p", 0, 3, 1)
d = st.sidebar.number_input("ARIMA d", 0, 2, 1)
q = st.sidebar.number_input("ARIMA q", 0, 3, 1)

train, test = train_test_split(df, split_year=split_year)

st.subheader("Raw data")
st.dataframe(df[["year", "energy"]])

st.subheader("Historical energy consumption")
st.line_chart(df["energy"])

# ---- Fit models ----
ols_model, train_with_t = fit_ols(train)
ols_pred_test = forecast_ols_on_test(train_with_t, test, ols_model)
ols_mae, ols_rmse, ols_mape = compute_metrics(test["energy"], ols_pred_test)

arima_model = fit_arima(train, order=(p, d, q))
arima_pred_test = forecast_arima_on_test(train, test, arima_model)
arima_mae, arima_rmse, arima_mape = compute_metrics(test["energy"], arima_pred_test)

garch_res = fit_garch(train)
garch_vol_fc = forecast_garch(garch_res, horizon=len(test))

# ---- Show forecasts ----
st.subheader("Test-period forecasts (levels)")
results = pd.DataFrame(
    {
        "year": test["year"].values,
        "actual_energy": test["energy"].values,
        "ols_forecast": ols_pred_test.values,
        "arima_forecast": arima_pred_test.values,
    },
    index=test.index,
)
st.dataframe(results)

st.subheader("Model accuracy on test period")
metrics_df = pd.DataFrame(
    {
        "Model": ["OLS", "ARIMA"],
        "MAE": [ols_mae, arima_mae],
        "RMSE": [ols_rmse, arima_rmse],
        "MAPE (%)": [ols_mape, arima_mape],
    }
).set_index("Model")
st.table(metrics_df)

st.subheader("Actual vs forecasts (test period)")
plot_df = results.set_index("year")[["actual_energy", "ols_forecast", "arima_forecast"]]
st.line_chart(plot_df)

st.subheader("Forecast volatility of growth (GARCH)")
garch_out = pd.DataFrame(
    {
        "year": test["year"].values,
        "volatility_pct": garch_vol_fc.values[: len(test)],
    },
    index=test.index,
)
st.dataframe(garch_out)

st.markdown(
    """
This dashboard:
- Shows historical annual energy consumption (2004–2024).  
- Compares OLS and ARIMA forecasts on the test years.  
- Displays GARCH-based forecast volatility of annual growth.
"""
)
