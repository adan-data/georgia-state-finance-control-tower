"""Variance analysis and budget trend module.

Designed for Georgia state budget/financial analyst roles (DBHDD, DPH, DCA, DPS).
Every function answers one of three business questions:
  - Are we spending our budget effectively?
  - Where is variance growing or compressing across years?
  - Which programs or periods need management attention?
"""

import pandas as pd
import numpy as np


def compute_budget_variance(df: pd.DataFrame,
                             budget_col: str = "budget_billion_usd",
                             actual_col: str = "actual_billion_usd",
                             year_col: str = "fiscal_year") -> pd.DataFrame:
    """Compute dollar and percent variance (actual minus budget) per year.

    Positive variance = over-budget (actuals exceeded appropriation).
    Negative variance = under-budget (unspent appropriation).

    Returns a copy of df with four new columns:
        variance_dollar   – actual minus budget
        variance_pct      – variance as % of budget
        execution_rate    – actual / budget * 100
        variance_flag     – 'Over', 'Under', or 'On target' (+/-2% band)
    """
    out = df.copy().sort_values(year_col)
    out["variance_dollar"] = out[actual_col] - out[budget_col]
    out["variance_pct"] = (out["variance_dollar"] / out[budget_col]) * 100
    out["execution_rate"] = (out[actual_col] / out[budget_col]) * 100

    def _flag(pct):
        if pd.isna(pct):
            return "Unknown"
        if pct > 2:
            return "Over budget"
        if pct < -2:
            return "Under budget"
        return "On target"

    out["variance_flag"] = out["variance_pct"].apply(_flag)
    return out


def compute_yoy_trends(df: pd.DataFrame,
                        cols: list = None,
                        year_col: str = "fiscal_year") -> pd.DataFrame:
    """Year-over-year absolute and percentage change for every numeric column.

    Args:
        df: DataFrame sorted by fiscal year.
        cols: Columns to compute YoY for. Defaults to all numeric cols.
        year_col: Name of the fiscal year column.

    Returns:
        DataFrame with _yoy_dollar and _yoy_pct suffixes added for each column.
    """
    out = df.copy().sort_values(year_col)
    if cols is None:
        cols = [c for c in out.select_dtypes(include=[np.number]).columns
                if c != year_col]
    for col in cols:
        out[f"{col}_yoy_dollar"] = out[col].diff()
        out[f"{col}_yoy_pct"] = out[col].pct_change() * 100
    return out


def compute_efficiency_ratios(df: pd.DataFrame,
                               budget_col: str = "budget_billion_usd",
                               employees_col: str = "employees",
                               served_col: str = "served_millions",
                               year_col: str = "fiscal_year") -> pd.DataFrame:
    """Compute unit-cost efficiency ratios.

    budget_per_employee_k  – budget ($K) per employee
    budget_per_served_m    – budget ($B) per million persons served

    Rising ratios indicate cost pressure even if total budget looks stable.
    """
    out = df.copy().sort_values(year_col)
    if employees_col in out.columns:
        out["budget_per_employee_k"] = (out[budget_col] * 1_000) / out[employees_col]
    if served_col in out.columns:
        out["budget_per_served_m"] = out[budget_col] / out[served_col]
    return out


def variance_risk_flags(df: pd.DataFrame,
                         variance_col: str = "variance_pct",
                         exec_col: str = "execution_rate",
                         year_col: str = "fiscal_year") -> pd.DataFrame:
    """Flag years that warrant management attention based on variance and execution.

    Flags produced:
        flag_low_execution    – execution rate below 95%
        flag_over_budget      – variance > +2%
        flag_high_variance    – absolute variance > 5% (either direction)
        flag_trending_up      – execution rising 3+ consecutive years
        flag_trending_down    – execution falling 3+ consecutive years
    """
    out = df.copy().sort_values(year_col)

    if variance_col in out.columns:
        out["flag_over_budget"] = out[variance_col] > 2
        out["flag_high_variance"] = out[variance_col].abs() > 5

    if exec_col in out.columns:
        out["flag_low_execution"] = out[exec_col] < 95

        # Rolling 3-year trend flag
        rolling_diff = out[exec_col].diff()
        out["flag_trending_up"] = (
            (rolling_diff > 0) &
            (rolling_diff.shift(1) > 0) &
            (rolling_diff.shift(2) > 0)
        )
        out["flag_trending_down"] = (
            (rolling_diff < 0) &
            (rolling_diff.shift(1) < 0) &
            (rolling_diff.shift(2) < 0)
        )

    return out


def management_summary(df: pd.DataFrame,
                        year_col: str = "fiscal_year",
                        budget_col: str = "budget_billion_usd",
                        actual_col: str = "actual_billion_usd") -> str:
    """Generate a plain-language management summary.

    Produces exactly the kind of brief a director or CFO would read:
    one paragraph with the key numbers and a clear recommendation.
    """
    df_s = df.sort_values(year_col)
    start_year = int(df_s[year_col].min())
    end_year = int(df_s[year_col].max())

    start_bud = df_s[budget_col].iloc[0]
    end_bud = df_s[budget_col].iloc[-1]
    growth_pct = ((end_bud - start_bud) / start_bud) * 100

    avg_exec = df_s["execution_rate"].mean() if "execution_rate" in df_s.columns else None
    low_exec_years = []
    if "flag_low_execution" in df_s.columns:
        low_exec_years = df_s.loc[df_s["flag_low_execution"], year_col].tolist()

    over_budget_years = []
    if "flag_over_budget" in df_s.columns:
        over_budget_years = df_s.loc[df_s["flag_over_budget"], year_col].tolist()

    lines = [
        f"MANAGEMENT SUMMARY: DHS Budget Trend {start_year}-{end_year}",
        "-" * 60,
        f"Total budget grew from ${start_bud:.2f}B to ${end_bud:.2f}B ({growth_pct:+.1f}%).",
    ]

    if avg_exec is not None:
        lines.append(f"Average execution rate: {avg_exec:.1f}%.")

    if low_exec_years:
        lines.append(f"Years with execution below 95%: {low_exec_years}. Review for lapsed appropriations.")
    else:
        lines.append("No years with execution below 95%. Appropriations are being used.")

    if over_budget_years:
        lines.append(f"Years where actuals exceeded budget by >2%: {over_budget_years}. Review for supplemental appropriations or carryovers.")
    else:
        lines.append("No years exceeded budget by more than 2%. Fiscal controls appear stable.")

    lines.append("")
    lines.append("RECOMMENDATION: Expand data coverage to include program-level and monthly actuals to support division-level management decisions.")

    return "\n".join(lines)
