"""Drift monitoring for Georgia DHS Finance Control Tower."""
import pandas as pd
import numpy as np
from pathlib import Path
from src.logging_config import get_logger

logger = get_logger(__name__)
OUT = Path('data_quality')
OUT.mkdir(parents=True, exist_ok=True)


def psi(expected, actual, bins=10):
    """Population Stability Index for one feature.

    Automatically uses value_counts for binary/categorical features
    and quantile bins for continuous features.
    Thresholds: PSI < 0.10 stable | 0.10–0.20 monitor | > 0.20 flag.
    """
    expected = pd.Series(expected).dropna()
    actual   = pd.Series(actual).dropna()
    if expected.empty or actual.empty:
        return np.nan

    n_unique = expected.nunique()

    if n_unique <= 5:                    # binary / categorical
        all_vals = pd.Index(sorted(set(expected.unique()) | set(actual.unique())))
        e = expected.value_counts(normalize=True).reindex(all_vals, fill_value=1e-6)
        a = actual.value_counts(normalize=True).reindex(all_vals, fill_value=1e-6)
    else:                                # continuous
        cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        if len(cuts) < 3:
            return np.nan
        e = pd.cut(expected, bins=cuts, include_lowest=True).value_counts(normalize=True, sort=False)
        a = pd.cut(actual,   bins=cuts, include_lowest=True).value_counts(normalize=True, sort=False)
        e = e.replace(0, 1e-6)
        a = a.reindex(e.index).fillna(1e-6)

    return float(((a - e) * np.log(a / e)).sum())


def run_feature_drift(train_df: pd.DataFrame, score_df: pd.DataFrame, cols):
    """Run PSI drift checks across a list of features."""
    logger.info("running feature drift checks on %s features", len(cols))
    rows = []
    for col in cols:
        if col in train_df.columns and col in score_df.columns:
            v = psi(train_df[col], score_df[col])
            rows.append({"feature": col, "psi": round(float(v), 4) if not np.isnan(v) else np.nan,
                         "status": "STABLE" if (v is not None and not np.isnan(v) and v < 0.10)
                                   else ("MONITOR" if (v is not None and not np.isnan(v) and v < 0.20)
                                         else ("FLAG" if (v is not None and not np.isnan(v)) else "N/A"))})
    rep = pd.DataFrame(rows)
    rep["drift_flag"] = (rep["psi"] >= 0.2).astype("Int64")
    rep.to_csv(OUT / "feature_drift_report.csv", index=False)
    logger.info("saved feature drift report")
    return rep
