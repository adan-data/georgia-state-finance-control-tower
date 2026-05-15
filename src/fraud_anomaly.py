import pandas as pd
import numpy as np
from src.logging_config import get_logger

logger = get_logger(__name__)


def add_amount_anomaly_flags(df: pd.DataFrame, amount_col='amount', group_col='vendor_name'):
    """Flag unusually large or small amounts within a peer group.

    Business value: helps separate routine spending from transactions that look
    unusual compared with a vendor's normal behavior.
    """
    logger.info('running amount anomaly checks by %s', group_col)
    work = df.copy()
    work[amount_col] = pd.to_numeric(work[amount_col], errors='coerce')
    grp_mean = work.groupby(group_col)[amount_col].transform('mean')
    grp_std = work.groupby(group_col)[amount_col].transform('std').replace(0, np.nan)
    work['vendor_amount_zscore'] = (work[amount_col] - grp_mean) / grp_std
    work['flag_amount_anomaly'] = (work['vendor_amount_zscore'].abs() >= 3).fillna(False).astype(int)
    logger.info('amount anomaly checks complete')
    return work
