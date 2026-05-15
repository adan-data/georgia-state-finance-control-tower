
import pandas as pd
import numpy as np


def load_dept_budget(path="data/processed/synthetic_dept_budget.csv"):
    return pd.read_csv(path)


def dept_execution_heatmap_data(df):
    """Pivot execution rate by department and fiscal year for heatmap display."""
    return df.pivot(index="department", columns="fiscal_year", values="execution_rate")


def dept_risk_flags(df):
    """
    Flag departments with meaningful risk signals.
    - over_budget: actual > budget by more than 2%
    - under_execution: execution rate below 95%
    - yoy_spike: year-over-year budget increase above 15%
    """
    df = df.copy()
    df["flag_over_budget"] = (df["variance_pct"] > 2).astype(int)
    df["flag_under_execution"] = (df["execution_rate"] < 95).astype(int)
    df["flag_yoy_spike"] = (df["yoy_budget_change_pct"].abs() > 15).astype(int)
    df["dept_risk_score"] = df[["flag_over_budget", "flag_under_execution", "flag_yoy_spike"]].sum(axis=1)
    return df


def vendor_concentration(txn_df, top_n=10):
    """Return vendor payment totals and share of total spend."""
    totals = txn_df.groupby("vendor_id")["amount"].sum().reset_index()
    totals = totals.rename(columns={"amount": "total_paid"})
    totals["share_pct"] = (totals["total_paid"] / totals["total_paid"].sum() * 100).round(2)
    return totals.sort_values("share_pct", ascending=False).head(top_n)


def dept_vendor_flow(txn_df):
    """Aggregate spend from each department to each vendor."""
    flow = txn_df.groupby(["department", "vendor_id"])["amount"].sum().reset_index()
    flow = flow.rename(columns={"amount": "total_paid"})
    return flow.sort_values("total_paid", ascending=False)


def split_transaction_summary(txn_df):
    """Summarise flagged split transactions by department and vendor."""
    splits = txn_df[txn_df["flag_split_transaction"] == 1]
    return (
        splits.groupby(["department", "vendor_id"])
        .agg(split_count=("transaction_id", "count"), total_amount=("amount", "sum"))
        .reset_index()
        .sort_values("split_count", ascending=False)
    )


def spend_velocity(txn_df):
    """
    Show proportion of yearly spend submitted outside business hours or on weekends.
    High off-hours ratios may indicate control gaps.
    """
    txn_df = txn_df.copy()
    grp = txn_df.groupby("department").agg(
        total_txns=("transaction_id", "count"),
        off_hours_txns=("flag_off_hours", "sum"),
        weekend_txns=("flag_weekend", "sum"),
        high_risk_txns=("risk_tier", lambda x: (x == "High").sum()),
    ).reset_index()
    grp["off_hours_pct"] = (grp["off_hours_txns"] / grp["total_txns"] * 100).round(1)
    grp["weekend_pct"] = (grp["weekend_txns"] / grp["total_txns"] * 100).round(1)
    grp["high_risk_pct"] = (grp["high_risk_txns"] / grp["total_txns"] * 100).round(1)
    return grp
