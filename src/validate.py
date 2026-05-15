"""Data validation helpers for Georgia DHS Finance Control Tower."""
import pandas as pd


def schema_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_null": [df[c].notna().sum() for c in df.columns],
    })


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "missing_count": [df[c].isna().sum() for c in df.columns],
        "missing_pct": [(df[c].isna().mean() * 100).round(2) for c in df.columns],
    })


def duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    n = df.duplicated().sum()
    return pd.DataFrame({"metric": ["duplicate_rows"], "value": [n]})


def final_validation_summary(df: pd.DataFrame) -> pd.DataFrame:
    issues = []
    if df.duplicated().sum() > 0:
        issues.append("Duplicate rows found")
    high_miss = [c for c in df.columns if df[c].isna().mean() > 0.5]
    if high_miss:
        issues.append(f"High missingness: {high_miss}")
    status = "pass" if not issues else "warn"
    return pd.DataFrame({
        "row_count": [len(df)],
        "col_count": [len(df.columns)],
        "issues": ["; ".join(issues) if issues else "none"],
        "status": [status],
    })
