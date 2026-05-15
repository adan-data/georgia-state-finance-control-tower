"""Fraud case queue builder for Georgia DHS Finance Control Tower."""
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def build_case_queue(df: pd.DataFrame) -> pd.DataFrame:
    """Return a ranked review queue from highest- to lowest-risk transaction.

    Uses fraud_risk_score if present; otherwise falls back to amount.
    Assigns High / Medium / Low tier based on score percentiles.
    """
    w = df.copy()

    # Ensure score column exists
    if "fraud_risk_score" not in w.columns:
        w["fraud_risk_score"] = (w["amount"] / w["amount"].max()).round(4)

    # Ensure tier column exists — assign based on score percentile
    if "fraud_review_tier" not in w.columns or w["fraud_review_tier"].nunique() < 2:
        p90 = w["fraud_risk_score"].quantile(0.90)
        p60 = w["fraud_risk_score"].quantile(0.60)
        w["fraud_review_tier"] = pd.cut(
            w["fraud_risk_score"],
            bins=[-0.001, p60, p90, float("inf")],
            labels=["Low", "Medium", "High"],
        )

    cols = [c for c in [
        "transaction_id", "vendor_name", "amount", "transaction_date",
        "fraud_risk_score", "fraud_review_tier",
        "flag_duplicate_payment", "flag_just_below_threshold",
        "flag_rapid_repeat", "flag_weekend", "flag_round_dollar", "flag_amount_anomaly",
    ] if c in w.columns]

    queue = w[cols].copy().sort_values("fraud_risk_score", ascending=False).reset_index(drop=True)
    logger.info("built case queue with %s rows", len(queue))
    return queue
