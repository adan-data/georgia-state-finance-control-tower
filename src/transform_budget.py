import pandas as pd


def standardize_budget(df: pd.DataFrame):
    cols = {c: c.strip().lower().replace(' ', '_') for c in df.columns}
    df = df.rename(columns=cols).copy()
    for col in df.columns:
        if 'amount' in col or 'budget' in col or 'expenditure' in col:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df
