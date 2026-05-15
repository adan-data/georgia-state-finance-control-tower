import pandas as pd
from pathlib import Path

OUT = Path('data_quality')
OUT.mkdir(exist_ok=True)


def reconcile_budget_actual(budget: pd.DataFrame, actual: pd.DataFrame, keys):
    merged = budget.merge(actual, on=keys, how='outer', indicator=True, suffixes=('_budget','_actual'))
    merged.to_csv(OUT / 'reconciliation_detail.csv', index=False)
    merged['_merge'].value_counts(dropna=False).rename_axis('merge_status').reset_index(name='count').to_csv(OUT / 'reconciliation_summary.csv', index=False)
    return merged
