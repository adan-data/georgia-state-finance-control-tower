"""Budget trend analysis module.

Designed for Georgia state budget/financial analyst roles.
These functions track compound growth, rolling averages,
trend direction, and stress-test scenarios against budget.
"""

import pandas as pd
import numpy as np


def compound_annual_growth_rate(df: pd.DataFrame,
                                  col: str = "budget_billion_usd",
                                  year_col: str = "fiscal_year") -> float:
    """Compute CAGR for a given numeric column over the full time period.

    Formula:  CAGR = (end / start) ^ (1 / years) - 1
    Returns decimal (e.g. 0.055 for 5.5%).
    """
    df_s = df.sort_values(year_col)
    n = len(df_s) - 1
    if n <= 0 or df_s[col].iloc[0] == 0:
        return np.nan
    return (df_s[col].iloc[-1] / df_s[col].iloc[0]) ** (1 / n) - 1


def rolling_avg(df: pd.DataFrame,
                col: str = "budget_billion_usd",
                window: int = 3,
                year_col: str = "fiscal_year") -> pd.DataFrame:
    """Add a rolling average column to smooth short-term fluctuations.

    Useful for separating structural trends from one-time events.
    """
    out = df.copy().sort_values(year_col)
    out[f"{col}_rolling_{window}yr"] = out[col].rolling(window, min_periods=1).mean()
    return out


def trend_direction(df: pd.DataFrame,
                    col: str = "budget_billion_usd",
                    year_col: str = "fiscal_year") -> str:
    """Classify the overall trend as Increasing, Decreasing, or Mixed.

    Uses a simple linear regression slope over all years.
    """
    df_s = df.sort_values(year_col).dropna(subset=[col])
    if len(df_s) < 2:
        return "Insufficient data"
    x = np.arange(len(df_s))
    slope = np.polyfit(x, df_s[col].values, 1)[0]
    if slope > 0.01:
        return "Increasing"
    if slope < -0.01:
        return "Decreasing"
    return "Mixed"


def budget_stress_scenarios(df: pd.DataFrame,
                              last_actual_col: str = "actual_billion_usd",
                              year_col: str = "fiscal_year",
                              horizon: int = 3) -> pd.DataFrame:
    """Project three fiscal-stress scenarios from the most recent actual.

    Scenarios:
        Flat       – actuals stay at current level (0% growth)
        Moderate   – actuals grow at 5% per year (policy expansion)
        Austere    – actuals shrink by 5% per year (budget cut environment)

    Returns a DataFrame of projected years and scenario values.
    """
    df_s = df.sort_values(year_col)
    base = df_s[last_actual_col].dropna().iloc[-1]
    last_year = int(df_s[year_col].max())

    rows = []
    for i in range(1, horizon + 1):
        yr = last_year + i
        rows.append({
            "fiscal_year": yr,
            "flat_scenario": base,
            "moderate_growth_5pct": base * (1.05 ** i),
            "austere_cut_5pct": base * (0.95 ** i),
        })
    return pd.DataFrame(rows)


def budget_trend_summary_table(df: pd.DataFrame,
                                 budget_col: str = "budget_billion_usd",
                                 actual_col: str = "actual_billion_usd",
                                 year_col: str = "fiscal_year") -> pd.DataFrame:
    """Single consolidated trend table for a management brief or dashboard.

    Columns:
        fiscal_year, budget, actual, variance_dollar, variance_pct,
        execution_rate, budget_yoy_pct, rolling_3yr_budget
    """
    out = df.copy().sort_values(year_col)
    out["variance_dollar"] = out[actual_col] - out[budget_col]
    out["variance_pct"] = (out["variance_dollar"] / out[budget_col]) * 100
    out["execution_rate"] = (out[actual_col] / out[budget_col]) * 100
    out["budget_yoy_pct"] = out[budget_col].pct_change() * 100
    out["rolling_3yr_budget"] = out[budget_col].rolling(3, min_periods=1).mean()
    return out[[year_col, budget_col, actual_col,
                "variance_dollar", "variance_pct", "execution_rate",
                "budget_yoy_pct", "rolling_3yr_budget"]]
