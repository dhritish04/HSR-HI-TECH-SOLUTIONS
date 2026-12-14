"""Business retention call-list optimizer and financial value utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

CALL_COST_INR = 300.0
RETENTION_SAVE_RATE = 0.40
CUSTOMER_VALUE_INR = 8000.0
EXPECTED_RETURN_PER_CHURNER = RETENTION_SAVE_RATE * CUSTOMER_VALUE_INR  # 3200.0
BREAK_EVEN_PROB = CALL_COST_INR / EXPECTED_RETURN_PER_CHURNER  # 0.09375
MAX_CALL_BUDGET = 400


def validate_probabilities(probs: np.ndarray) -> np.ndarray:
    """Ensure predicted probabilities are 1D, finite, and within [0, 1]."""
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D probability array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities contain NaN or infinite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("Probabilities must lie within [0, 1].")
    return arr


def expected_call_value(probs: np.ndarray) -> np.ndarray:
    """Compute per-customer expected net INR value: 3200*p - 300."""
    p = validate_probabilities(probs)
    return EXPECTED_RETURN_PER_CHURNER * p - CALL_COST_INR


def select_call_list(
    probs: np.ndarray,
    *,
    max_calls: int = MAX_CALL_BUDGET,
    min_value: float = 0.0,
) -> np.ndarray:
    """Select up to ``max_calls`` customers with strictly positive expected net value.

    Ranks by expected net value descending (equivalently ``probs`` descending) using
    a stable deterministic tie-breaker preserving original input order.
    """
    p = validate_probabilities(probs)
    n = len(p)
    contact = np.zeros(n, dtype=int)
    if max_calls <= 0 or n == 0:
        return contact

    values = EXPECTED_RETURN_PER_CHURNER * p - CALL_COST_INR
    # Stable mergesort preserves original row order on exact ties
    order = np.argsort(-values, kind="mergesort")
    eligible = order[values[order] > min_value][:max_calls]
    contact[eligible] = 1
    return contact


def select_production_call_list(
    probs: np.ndarray,
    *,
    requested_max_calls: int = MAX_CALL_BUDGET,
    min_value: float = 0.0,
) -> np.ndarray:
    """Select retention calls while strictly enforcing the global MAX_CALL_BUDGET (400) cap."""
    p = validate_probabilities(probs)
    effective_budget = min(
        MAX_CALL_BUDGET,
        max(int(requested_max_calls), 0),
        len(p),
    )
    return select_call_list(p, max_calls=effective_budget, min_value=min_value)


def compute_expected_net_value(probs: np.ndarray, contact: np.ndarray) -> float:
    """Sum probability-based expected net INR value over contacted customers."""
    p = validate_probabilities(probs)
    c = np.asarray(contact, dtype=float)
    return float(np.sum(c * (EXPECTED_RETURN_PER_CHURNER * p - CALL_COST_INR)))


def compute_label_net_value(y_true: np.ndarray, contact: np.ndarray) -> float:
    """Compute label-conditioned expected net INR value: 3200*TP - 300*K."""
    y = np.asarray(y_true, dtype=float)
    c = np.asarray(contact, dtype=float)
    calls = float(c.sum())
    true_churners_called = float((y * c).sum())
    return true_churners_called * EXPECTED_RETURN_PER_CHURNER - calls * CALL_COST_INR


def expected_random_net_value(churn_rate: float, n_calls: int) -> float:
    """Expected net INR value of calling ``n_calls`` customers uniformly at random."""
    return float(n_calls * (churn_rate * EXPECTED_RETURN_PER_CHURNER - CALL_COST_INR))


def net_value_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    max_k: int = 600,
    step: int = 20,
) -> pd.DataFrame:
    """Evaluate expected and label-conditioned net value across call budgets K."""
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(probs)
    order = np.argsort(-p, kind="mergesort")
    churn_rate = float(y.mean())

    rows = []
    upper = min(max_k, len(y))
    for k in range(0, upper + 1, step):
        idx = order[:k]
        exp_net = float(np.sum(EXPECTED_RETURN_PER_CHURNER * p[idx] - CALL_COST_INR)) if k > 0 else 0.0
        lbl_net = float(y[idx].sum() * EXPECTED_RETURN_PER_CHURNER - k * CALL_COST_INR) if k > 0 else 0.0
        prec = float(y[idx].mean()) if k > 0 else 0.0
        rec = float(y[idx].sum() / y.sum()) if (k > 0 and y.sum() > 0) else 0.0
        min_p = float(p[idx[-1]]) if k > 0 else 1.0
        rows.append(
            {
                "k_calls": k,
                "min_prob": min_p,
                "precision": prec,
                "recall": rec,
                "expected_net_inr": exp_net,
                "label_net_inr": lbl_net,
                "random_net_inr": expected_random_net_value(churn_rate, k),
            }
        )
    return pd.DataFrame(rows)
