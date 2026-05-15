"""Core pipeline runner for Georgia DHS Finance Control Tower.

Run from the project root:
    python -c "from src.pipeline_runner import run_verified_metrics_pipeline as r; r()"
"""
from pathlib import Path
import pandas as pd
from src.logging_config import get_logger
from src.validate import (schema_report, missingness_report,
                          duplicate_report, final_validation_summary)
from src.reporting import write_management_summary

logger = get_logger(__name__)


def run_verified_metrics_pipeline(
        input_file: str = "data/processed/dhs_verified_annual_metrics.csv"):
    """Run validation + management summary for the verified annual metrics layer."""
    input_path = Path(input_file)
    logger.info("starting verified metrics pipeline using %s", input_path)

    df = pd.read_csv(input_path)

    schema     = schema_report(df)
    missing    = missingness_report(df)
    duplicates = duplicate_report(df)
    summary    = final_validation_summary(df)

    # duplicate_report returns a DataFrame with columns 'metric' and 'value'
    dup_count = int(duplicates.loc[duplicates["metric"] == "duplicate_rows", "value"].iloc[0])
    row_count = int(summary["row_count"].iloc[0])
    status    = str(summary["status"].iloc[0])

    logger.info("validation complete — rows=%s duplicates=%s status=%s",
                row_count, dup_count, status)

    management_rows = [{
        "artifact":       "verified_metrics_pipeline",
        "row_count":      row_count,
        "duplicate_rows": dup_count,
        "status":         status,
        "message": (
            "Verified annual metrics layer processed successfully. "
            "Use for executive context and trend analysis. "
            "Division-level decisions require expanded source extraction."
        ),
    }]
    mgmt = write_management_summary(
        management_rows, "verified_metrics_management_summary.csv")

    logger.info("verified metrics pipeline completed successfully")

    print("\n=== Pipeline Complete ===")
    print(f"  Rows:       {row_count}")
    print(f"  Duplicates: {dup_count}")
    print(f"  Status:     {status}")
    print("  Output:     artifacts/verified_metrics_management_summary.csv")

    return {
        "schema_report":       schema,
        "missingness_report":  missing,
        "duplicate_report":    duplicates,
        "validation_summary":  summary,
        "management_summary":  mgmt,
    }
