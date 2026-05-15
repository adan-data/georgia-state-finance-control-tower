import pandas as pd
import numpy as np


def add_risk_flags(df: pd.DataFrame, budget_col='budget_amount', actual_col='actual_expenditure'):
    out = df.copy()
    out['variance_amount'] = out[actual_col] - out[budget_col]
    out['variance_pct'] = np.where(out[budget_col].fillna(0) != 0, out['variance_amount'] / out[budget_col], np.nan)
    out['risk_flag'] = np.select(
        [out['variance_pct'] > 0.10, out['variance_pct'] < -0.20],
        ['OVER_BUDGET_RISK', 'UNDER_EXECUTION_RISK'],
        default='NORMAL'
    )
    return out
