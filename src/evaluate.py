"""Temporal split enforcement (60-day maturation) and model evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.optimize import (
    compute_expected_net_value,
    compute_label_net_value,
    expected_random_net_value,
    select_call_list,
    validate_probabilities,
)

LABEL_MATURATION_DAYS = 60


def get_matured_training_mask(
    df: pd.DataFrame,
    scoring_date: str | pd.Timestamp,
    *,
    maturation_days: int = LABEL_MATURATION_DAYS,
) -> pd.Series:
    """Return boolean mask for rows whose 60-day outcome matured by ``scoring_date``.

    Enforces ``snapshot_date + timedelta(days=maturation_days) <= scoring_date``.
    """
    snap_dates = pd.to_datetime(df["snapshot_month"])
    cutoff = pd.Timestamp(scoring_date)
    return (snap_dates + pd.Timedelta(days=maturation_days)) <= cutoff


def evaluate_model(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    max_calls: int,
) -> dict[str, float]:
    """Compute ranking, calibration, and business metrics for a call budget."""
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(probs)
    contact = select_call_list(p, max_calls=max_calls)
    k = int(contact.sum())

    prec_k = float(precision_score(y, contact, zero_division=0)) if k > 0 else 0.0
    rec_k = float(recall_score(y, contact, zero_division=0)) if k > 0 else 0.0

    exp_net = compute_expected_net_value(p, contact)
    lbl_net = compute_label_net_value(y, contact)
    rnd_net = expected_random_net_value(float(y.mean()), n_calls=k)

    return {
        "n_rows": int(len(y)),
        "churn_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "accuracy_at_0_5": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "calls_made": k,
        "precision_at_k": prec_k,
        "recall_at_k": rec_k,
        "expected_net_inr": exp_net,
        "label_net_inr": lbl_net,
        "random_net_inr": rnd_net,
        "lift_vs_random_inr": lbl_net - rnd_net,
    }
