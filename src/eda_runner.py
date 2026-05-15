
import pandas as pd
from pathlib import Path
from validate import (
    schema_report, missingness_report, duplicate_report,
    range_check_report, category_standardization_report,
    date_continuity_report, outlier_report, final_validation_summary
)


def run_full_eda(df: pd.DataFrame):
    schema_report(df)
    missingness_report(df)
    duplicate_report(df)
    range_check_report(df, {
        'budget_amount': (0, 10_000_000_000),
        'actual_expenditure': (0, 10_000_000_000),
        'variance_pct': (-5, 5),
    })
    category_standardization_report(df, ['agency', 'division', 'fund_type'])
    date_continuity_report(df, 'period_date')
    outlier_report(df, ['budget_amount', 'actual_expenditure', 'variance_amount', 'variance_pct'])
    final_validation_summary(df)
