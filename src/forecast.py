
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


def add_time_index_forecast(df: pd.DataFrame, date_col: str, value_col: str, periods_ahead: int = 3):
    work = df[[date_col, value_col]].dropna().copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values(date_col)
    if len(work) < 4:
        return pd.DataFrame(columns=[date_col, 'forecast'])
    work['time_index'] = np.arange(len(work))
    model = LinearRegression().fit(work[['time_index']], work[value_col])
    future_idx = np.arange(len(work), len(work) + periods_ahead)
    future_dates = pd.date_range(work[date_col].max(), periods=periods_ahead + 1, freq='M')[1:]
    forecast = model.predict(future_idx.reshape(-1, 1))
    return pd.DataFrame({date_col: future_dates, 'forecast': forecast})
