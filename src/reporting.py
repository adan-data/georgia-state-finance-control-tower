from pathlib import Path
import pandas as pd
from src.logging_config import get_logger

logger = get_logger(__name__)
OUT = Path('artifacts')
OUT.mkdir(parents=True, exist_ok=True)


def write_management_summary(summary_rows, file_name='management_summary.csv'):
    """Write a small management-facing summary artifact.

    Business value: a project becomes more useful when analysis outputs are easy
    to hand to a manager, reviewer, or hiring panel without extra cleanup.
    """
    df = pd.DataFrame(summary_rows)
    path = OUT / file_name
    df.to_csv(path, index=False)
    logger.info('saved management summary to %s', path)
    return df
