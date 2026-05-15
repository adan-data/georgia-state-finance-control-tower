
import pandas as pd
import numpy as np


def build_kpis(df: pd.DataFrame, budget_col='budget_amount', actual_col='actual_expenditure'):
    total_budget = df[budget_col].sum()
    total_actual = df[actual_col].sum()
    variance = total_actual - total_budget
    execution_rate = np.nan if total_budget == 0 else total_actual / total_budget
    return pd.DataFrame([{
        'total_budget': total_budget,
        'total_actual': total_actual,
        'variance': variance,
        'execution_rate': execution_rate,
        'record_count': len(df)
    }])
