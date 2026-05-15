from pathlib import Path
from datetime import datetime
import pandas as pd
from src.logging_config import get_logger

logger = get_logger(__name__)
REGISTRY = Path('models/model_registry.csv')
REGISTRY.parent.mkdir(parents=True, exist_ok=True)


def register_model(model_name, model_version, dataset_version, metrics: dict, status='candidate', notes=''):
    """Register a model run and its key metadata.

    Business value: supports traceability, auditability, and promotion control.
    Teams should be able to answer which model ran, on what data, with which
    results, and whether it was approved for use.
    """
    row = {
        'model_name': model_name,
        'model_version': model_version,
        'dataset_version': dataset_version,
        'registered_at': datetime.utcnow().isoformat(),
        'status': status,
        'notes': notes,
    }
    for k, v in metrics.items():
        row[k] = v
    df = pd.DataFrame([row])
    if REGISTRY.exists():
        existing = pd.read_csv(REGISTRY)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(REGISTRY, index=False)
    logger.info('registered model %s version %s', model_name, model_version)
