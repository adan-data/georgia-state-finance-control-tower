import pandas as pd
import numpy as np
from src.logging_config import get_logger

logger = get_logger(__name__)


def generate_synthetic_transactions(n=5000, seed=42, out_file='data/processed/synthetic_dhs_transactions.csv'):
    """Generate clearly labeled synthetic transactions for fraud prototyping.

    Business value: lets the project demonstrate monitoring, scoring, and queue
    building in a realistic way when public transaction-level DHS payment data
    is not available.
    """
    logger.info('generating %s synthetic transactions', n)
    rng = np.random.default_rng(seed)
    vendors = ['Vendor A', 'Vendor B', 'Vendor C', 'Vendor D', 'Vendor E']
    dates = pd.date_range('2024-07-01', periods=365, freq='D')
    df = pd.DataFrame({
        'transaction_id': [f'TX{i:06d}' for i in range(n)],
        'transaction_date': rng.choice(dates, size=n),
        'vendor_name': rng.choice(vendors, size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10]),
        'invoice_number': [f'INV{rng.integers(10000,99999)}' for _ in range(n)],
        'amount': np.round(rng.lognormal(mean=7.6, sigma=0.7, size=n), 2),
        'source_type': 'synthetic'
    })
    Path = __import__('pathlib').Path
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info('saved synthetic transactions to %s', out_path)
    return df
