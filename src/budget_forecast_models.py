"""Budget forecasting models for Georgia DHS.

Designed for Budget Analyst and Financial Analyst roles.
Three models deliberately kept simple and explainable:
  baseline_last_value  - naive benchmark (last year repeats)
  linear_trend         - ordinary least squares trend
  ridge_trend          - regularised linear trend (guards against overfitting on short series)

Every function returns a ForecastResult dataclass with model name,
MAE, RMSE, horizon, and a forecast DataFrame so notebooks can focus
on interpretation rather than model mechanics.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class ForecastResult:
    model: str
    mae: float
    rmse: float
    horizon_years: int
    forecast_df: pd.DataFrame


def _prepare(df, value_col="budget_billion_usd", year_col="fiscal_year"):
    w = df[[year_col, value_col]].dropna().sort_values(year_col).copy()
    w["t"] = np.arange(len(w))
    return w, value_col, year_col


def baseline_last_value(df, horizon_years=3):
    w, vc, yc = _prepare(df)
    if len(w) < 3:
        last = w[vc].iloc[-1]
        last_yr = int(w[yc].max())
        fc = pd.DataFrame({"fiscal_year": range(last_yr+1, last_yr+horizon_years+1), vc: last})
        return ForecastResult("baseline_last_value", 0.0, 0.0, horizon_years, fc)
    train, test = w.iloc[:-2], w.iloc[-2:]
    pred = np.repeat(train[vc].iloc[-1], len(test))
    mae = mean_absolute_error(test[vc], pred)
    rmse = mean_squared_error(test[vc], pred) ** 0.5
    last_yr = int(w[yc].max())
    fc = pd.DataFrame({"fiscal_year": range(last_yr+1, last_yr+horizon_years+1),
                       vc: np.repeat(train[vc].iloc[-1], horizon_years)})
    return ForecastResult("baseline_last_value", mae, rmse, horizon_years, fc)


def linear_trend(df, horizon_years=3):
    w, vc, yc = _prepare(df)
    if len(w) < 3:
        return baseline_last_value(df, horizon_years)
    train, test = w.iloc[:-2], w.iloc[-2:]
    mdl = LinearRegression().fit(train[["t"]], train[vc])
    mae = mean_absolute_error(test[vc], mdl.predict(test[["t"]]))
    rmse = mean_squared_error(test[vc], mdl.predict(test[["t"]])) ** 0.5
    last_t = int(w["t"].max())
    last_yr = int(w[yc].max())
    fut_t = np.arange(last_t+1, last_t+horizon_years+1).reshape(-1, 1)
    fc = pd.DataFrame({"fiscal_year": range(last_yr+1, last_yr+horizon_years+1),
                       vc: mdl.predict(fut_t)})
    return ForecastResult("linear_trend", mae, rmse, horizon_years, fc)


def ridge_trend(df, alpha=1.0, horizon_years=3):
    w, vc, yc = _prepare(df)
    if len(w) < 3:
        return baseline_last_value(df, horizon_years)
    train, test = w.iloc[:-2], w.iloc[-2:]
    mdl = Ridge(alpha=alpha).fit(train[["t"]], train[vc])
    mae = mean_absolute_error(test[vc], mdl.predict(test[["t"]]))
    rmse = mean_squared_error(test[vc], mdl.predict(test[["t"]])) ** 0.5
    last_t = int(w["t"].max())
    last_yr = int(w[yc].max())
    fut_t = np.arange(last_t+1, last_t+horizon_years+1).reshape(-1, 1)
    fc = pd.DataFrame({"fiscal_year": range(last_yr+1, last_yr+horizon_years+1),
                       vc: mdl.predict(fut_t)})
    return ForecastResult("ridge_trend", mae, rmse, horizon_years, fc)
