import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

import joblib

from src.variance_analysis import compute_budget_variance
from src.validate import final_validation_summary

DATA = Path("data") / "processed"
MODELS = Path("models")


def test_verified_metrics_schema_basic():
    df = pd.read_csv(DATA / "dhs_verified_annual_metrics.csv")
    expected_cols = {"fiscal_year", "budget_billion_usd", "execution_rate"}
    assert expected_cols.issubset(df.columns), "Verified metrics is missing core columns."


def test_variance_has_no_nulls_in_core_measures():
    df = pd.read_csv(DATA / "dhs_verified_annual_metrics.csv")
    vdf = compute_budget_variance(df)
    core = vdf[["budget_billion_usd", "actual_billion_usd", "execution_rate"]]
    assert not core.isna().any().any(), "Core variance measures contain nulls."


def test_final_validation_status_not_fail():
    df = pd.read_csv(DATA / "dhs_verified_annual_metrics.csv")
    summary = final_validation_summary(df)
    status = str(summary["status"].iloc[0]).lower()
    assert status in {"pass", "warn"}, f"Validation status is {status}, expected pass/warn."


def test_budget_trend_model_loads_and_predicts():
    model_path = MODELS / "budget_linear_trend.joblib"
    if not model_path.exists():
        # Allow running tests before models are built – this becomes a no-op.
        return

    model = joblib.load(model_path)
    preds = model.predict([[2027]])
    assert preds.shape == (1,), "Budget trend model did not return a single prediction."
