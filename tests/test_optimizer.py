"""Unit tests for the business call-list optimizer."""

from __future__ import annotations

import numpy as np
import pytest

from src.optimize import BREAK_EVEN_PROB, select_call_list


def test_optimizer_break_even_and_zero_profitable() -> None:
    probs = np.array([0.05, BREAK_EVEN_PROB, 0.094, 0.50])
    contact = select_call_list(probs, max_calls=10)
    assert list(contact) == [0, 0, 1, 1]

    none_profitable = np.array([0.01, 0.05, 0.09])
    assert list(select_call_list(none_profitable, max_calls=10)) == [0, 0, 0]


def test_optimizer_budget_cap_and_stable_tie_breaking() -> None:
    probs = np.array([0.40, 0.40, 0.40, 0.25])
    contact = select_call_list(probs, max_calls=2)
    assert list(contact) == [1, 1, 0, 0]
    assert list(select_call_list(probs, max_calls=0)) == [0, 0, 0, 0]


def test_optimizer_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        select_call_list(np.array([0.2, np.nan]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        select_call_list(np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        select_call_list(np.array([0.5, 1.2]))
