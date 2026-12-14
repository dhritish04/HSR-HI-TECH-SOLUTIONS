"""Unit tests for the business call-list optimizer and hard production cap."""

from __future__ import annotations

import numpy as np
import pytest

from src.optimize import (
    BREAK_EVEN_PROB,
    MAX_CALL_BUDGET,
    select_call_list,
    select_production_call_list,
)


def test_optimizer_break_even_and_fewer_profitable_than_budget() -> None:
    probs = np.array([0.05, BREAK_EVEN_PROB, 0.094, 0.50])
    contact = select_call_list(probs, max_calls=10)
    assert list(contact) == [0, 0, 1, 1]
    assert int(contact.sum()) == 2  # stops below budget when only 2 are profitable

    none_profitable = np.array([0.01, 0.05, 0.09])
    assert list(select_call_list(none_profitable, max_calls=10)) == [0, 0, 0]


def test_optimizer_budget_cap_and_stable_tie_breaking() -> None:
    probs = np.array([0.40, 0.40, 0.40, 0.25])
    contact = select_call_list(probs, max_calls=2)
    assert list(contact) == [1, 1, 0, 0]
    assert list(select_call_list(probs, max_calls=0)) == [0, 0, 0, 0]


def test_production_optimizer_enforces_hard_400_cap_on_oversized_input() -> None:
    probs = np.linspace(0.20, 0.90, 600)
    # Requesting 500 calls on 600 profitable candidates must still hard-cap at 400
    contact_500 = select_production_call_list(probs, requested_max_calls=500)
    assert int(contact_500.sum()) == MAX_CALL_BUDGET

    # Requesting negative or zero budget yields 0 calls
    assert int(select_production_call_list(probs, requested_max_calls=0).sum()) == 0
    assert int(select_production_call_list(probs, requested_max_calls=-10).sum()) == 0

    # Smaller budget <= 400 is respected
    assert int(select_production_call_list(probs, requested_max_calls=150).sum()) == 150


def test_optimizer_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        select_call_list(np.array([0.2, np.nan]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        select_call_list(np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        select_call_list(np.array([0.5, 1.2]))
