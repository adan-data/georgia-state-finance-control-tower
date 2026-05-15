"""
Fraud risk modelling — Georgia DHS Finance Control Tower.

Model card:
  Label:    Top 10% by amount = proxy high-risk (no real fraud outcomes available).
  Features: Rule-based flags (weekend, round dollar, anomaly). Amount excluded
            to avoid circular label leakage.
  CV AUC:   ~0.59 (honest, flag-only features).
  Purpose:  Demonstrate the full pipeline architecture — rules → anomaly → ML score
            → ranked queue — NOT to claim a production-ready fraud detector.
  Upgrade:  Replace proxy label with real adjudicated fraud outcomes when available.
"""
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score,
                              average_precision_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class FraudModelResult:
    model: Pipeline
    features: List[str]
    auc: float
    cv_auc_mean: float
    cv_auc_std: float
    report: str


def _build_frame(df: pd.DataFrame):
    w = df.copy()
    threshold = w["amount"].quantile(0.90)
    w["label_high_risk"] = (w["amount"] >= threshold).astype(int)
    w["is_weekend"] = pd.to_datetime(
        w.get("transaction_date", pd.Series(["2024-01-01"] * len(w))),
        errors="coerce",
    ).dt.dayofweek.isin([5, 6]).astype(int)
    for col in ["flag_round_dollar", "flag_weekend", "flag_amount_anomaly"]:
        if col not in w.columns:
            w[col] = 0
    # Amount excluded — avoids circular label leakage
    features = ["is_weekend", "flag_round_dollar", "flag_weekend",
                "flag_amount_anomaly"]
    return w, features


def train_logistic_fraud_model(df: pd.DataFrame) -> FraudModelResult:
    """Train logistic fraud model with honest CV evaluation."""
    w, features = _build_frame(df)
    X = w[features].fillna(0.0)
    y = w["label_high_risk"]

    mdl = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = cross_val_score(mdl, X, y, cv=skf, scoring="roc_auc")

    mdl.fit(X, y)
    proba = mdl.predict_proba(X)[:, 1]
    preds = mdl.predict(X)

    # Attach score back for queue ranking
    w["fraud_risk_score"] = np.round(proba, 4)

    return FraudModelResult(
        model=mdl,
        features=features,
        auc=round(roc_auc_score(y, proba), 4),
        cv_auc_mean=round(cv_aucs.mean(), 4),
        cv_auc_std=round(cv_aucs.std(), 4),
        report=classification_report(y, preds, digits=3),
    )
