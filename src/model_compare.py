import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.logging_config import get_logger

logger = get_logger(__name__)


def compare_baseline_vs_linear(df: pd.DataFrame, date_col: str, value_col: str):
    """Compare a simple baseline forecast to a linear trend model.

    The business goal is clarity, not complexity. This comparison answers a
    practical question: does a model add enough value to justify using it over a
    transparent baseline that leadership can easily understand?
    """
    logger.info('starting model comparison for %s', value_col)
    work = df[[date_col, value_col]].dropna().copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values(date_col)

    if len(work) < 6:
        logger.warning('insufficient data for robust model comparison')
        return pd.DataFrame([{'model': 'insufficient_data', 'mae': np.nan, 'rmse': np.nan}])

    work['t'] = np.arange(len(work))
    train = work.iloc[:-2].copy()
    test = work.iloc[-2:].copy()

    # Baseline uses the most recent known value as the next expected value.
    baseline_pred = np.repeat(train[value_col].iloc[-1], len(test))
    baseline_mae = mean_absolute_error(test[value_col], baseline_pred)
    baseline_rmse = mean_squared_error(test[value_col], baseline_pred) ** 0.5

    # Linear regression tests whether the trend signal improves forecast quality.
    model = LinearRegression().fit(train[['t']], train[value_col])
    linear_pred = model.predict(test[['t']])
    linear_mae = mean_absolute_error(test[value_col], linear_pred)
    linear_rmse = mean_squared_error(test[value_col], linear_pred) ** 0.5

    rep = pd.DataFrame([
        {'model': 'baseline_last_value', 'mae': baseline_mae, 'rmse': baseline_rmse},
        {'model': 'linear_regression', 'mae': linear_mae, 'rmse': linear_rmse},
    ]).sort_values('rmse')
    logger.info('model comparison complete')
    return rep
