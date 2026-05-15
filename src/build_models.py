from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

DATA = Path("data") / "processed"
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)


def build_budget_trend_model():
    """Train a simple linear regression on DHS fiscal-year budget
    and persist it to models/budget_linear_trend.joblib.

    This is the same family of model used in the Forecasting Scenarios page.
    """
    metrics_path = DATA / "dhs_verified_annual_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    df = pd.read_csv(metrics_path).sort_values("fiscal_year")
    if "budget_billion_usd" not in df.columns:
        raise ValueError("Expected 'budget_billion_usd' in verified metrics.")

    X = df[["fiscal_year"]].values
    y = df["budget_billion_usd"].values
    model = LinearRegression().fit(X, y)

    out_path = MODELS / "budget_linear_trend.joblib"
    joblib.dump(model, out_path)
    print(f"Saved budget trend model to {out_path}")


def build_fraud_logistic_model():
    """Train a simple logistic regression on the synthetic transaction layer
    and persist it to models/fraud_logistic_model.joblib if labels exist.

    This is an example of how a fraud model would be packaged for reuse.
    """
    tx_path = DATA / "synthetic_dhs_transactions.csv"
    if not tx_path.exists():
        print(f"Skipping fraud model build – missing {tx_path}")
        return

    tx = pd.read_csv(tx_path)

    feature_cols = [
        c for c in ["amount", "flag_amount_anomaly", "flag_round_dollar", "flag_weekend"]
        if c in tx.columns
    ]
    if not feature_cols or "label_fraud" not in tx.columns:
        print("Skipping fraud model build – need feature cols and 'label_fraud'.")
        return

    X = tx[feature_cols].values
    y = tx["label_fraud"].astype(int).values

    clf = LogisticRegression(max_iter=1000).fit(X, y)
    out_path = MODELS / "fraud_logistic_model.joblib"
    joblib.dump(clf, out_path)
    print(f"Saved fraud logistic model to {out_path}")


if __name__ == "__main__":
    build_budget_trend_model()
    build_fraud_logistic_model()
    print("Model build complete.")
