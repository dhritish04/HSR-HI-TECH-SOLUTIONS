"""Unit tests for data cleaning, feature isolation, schema validation, and leakage immunity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predict import predict_file
from src.clean import (
    LEAKAGE_COLUMNS,
    clean_age,
    clean_dataframe,
    normalize_autopay,
    normalize_city,
)
from src.evaluate import get_matured_training_mask
from src.features import build_preprocessor


def _sample_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "customer_id": "NS100001",
        "snapshot_month": "2026-07-01",
        "signup_date": "2025-07-01",
        "city": "  RANCHI ",
        "age": 32.0,
        "plan_type": "Standard",
        "contract_type": "month-to-month",
        "monthly_charge": 800.0,
        "tenure_months": -12,
        "payment_method": "UPI",
        "autopay": "yes",
        "avg_speed_mbps": 85.0,
        "outage_hours_90d": 2.5,
        "support_tickets_90d": 1,
        "late_payments_12m": 0,
        "data_usage_gb": 150.0,
        "days_since_last_login": 4.0,
        "last_ticket_note": np.nan,
        "retention_offer_sent": 1,
        "final_bill_amount": 999.0,
    }
    base.update(overrides)
    return base


def test_city_and_autopay_normalization() -> None:
    cities = normalize_city(pd.Series(["  RANCHI ", "bengaluru", None, ""]))
    assert list(cities) == ["Ranchi", "Bengaluru", "Unknown", "Unknown"]

    autopay = normalize_autopay(pd.Series(["Y", "yes", "1", "N", "no", "0"]))
    assert list(autopay) == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_age_sentinels_and_negative_tenure_repair() -> None:
    ages = clean_age(pd.Series([0.0, 17.0, 18.0, 69.0, 999.0, np.nan]))
    assert np.isnan(ages.iloc[0])
    assert np.isnan(ages.iloc[1])
    assert ages.iloc[2] == 18.0
    assert ages.iloc[3] == 69.0
    assert np.isnan(ages.iloc[4])
    assert np.isnan(ages.iloc[5])

    df = pd.DataFrame([_sample_row(age=999.0, tenure_months=-12)])
    cleaned = clean_dataframe(df, is_train=False)
    assert np.isnan(cleaned.loc[0, "age"])
    assert cleaned.loc[0, "tenure_months"] == 12.0


def test_train_dedup_vs_inference_preservation_and_schema() -> None:
    df = pd.DataFrame([_sample_row(), _sample_row()])
    assert len(clean_dataframe(df, is_train=True)) == 1
    assert len(clean_dataframe(df, is_train=False)) == 2
    for col in LEAKAGE_COLUMNS:
        assert col not in clean_dataframe(df, is_train=False).columns

    bad = df.drop(columns=["contract_type"])
    with pytest.raises(ValueError, match="missing required columns"):
        clean_dataframe(bad, is_train=False)


def test_three_way_ticket_feature_isolation() -> None:
    rows = [
        _sample_row(customer_id="NS1", last_ticket_note="Slow speed again in evening"),
        _sample_row(customer_id="NS2", last_ticket_note="Billing dispute - charged twice"),
        _sample_row(customer_id="NS3", last_ticket_note="Wants to cancel if not fixed"),
        _sample_row(customer_id="NS4", last_ticket_note=np.nan),
    ]
    df = clean_dataframe(pd.DataFrame(rows), is_train=False)

    prep_a = build_preprocessor(include_raw_charge=False, include_note_presence=False, include_text=False)
    prep_a.fit(df)
    names_a = list(prep_a.named_steps["preprocess"].get_feature_names_out())
    assert not any("has_ticket_note" in n or n.startswith("text__") or "monthly_charge" in n for n in names_a)

    prep_b = build_preprocessor(include_raw_charge=False, include_note_presence=True, include_text=False)
    prep_b.fit(df)
    names_b = list(prep_b.named_steps["preprocess"].get_feature_names_out())
    assert any("has_ticket_note" in n for n in names_b)
    assert not any(n.startswith("text__") for n in names_b)


def test_maturation_mask_60_day_rule() -> None:
    df = pd.DataFrame(
        {
            "snapshot_month": [
                "2026-05-01",
                "2026-06-01",
                "2026-07-01",
                "2026-08-01",
            ]
        }
    )
    jul_mask = get_matured_training_mask(df, "2026-07-01")
    assert list(jul_mask) == [True, False, False, False]
    sep_mask = get_matured_training_mask(df, "2026-09-01")
    assert list(sep_mask) == [True, True, True, False]


def test_leakage_poisoning_and_cli_500_call_cap_on_test_data(tmp_path: Path) -> None:
    test_path = Path("data/test.csv")
    model_path = Path("models/best_model.joblib")
    if not (test_path.exists() and model_path.exists()):
        pytest.skip("Requires local data/test.csv and models/best_model.joblib")

    raw = pd.read_csv(test_path).head(50).copy()
    clean_in = tmp_path / "clean_in.csv"
    poison_in = tmp_path / "poison_in.csv"
    out_a = tmp_path / "out_a.csv"
    out_b = tmp_path / "out_b.csv"

    raw.to_csv(clean_in, index=False)
    poisoned = raw.copy()
    poisoned["retention_offer_sent"] = 1
    poisoned["final_bill_amount"] = 1234.56
    poisoned.to_csv(poison_in, index=False)

    df_a = predict_file(clean_in, out_a, model_path=model_path, max_calls=10)
    df_b = predict_file(poison_in, out_b, model_path=model_path, max_calls=10)
    pd.testing.assert_frame_equal(df_a, df_b)

    # Verify fresh-process CLI enforces global <= 400 cap even when --max-calls 500 is passed
    out_500 = tmp_path / "out_500.csv"
    proc = subprocess.run(
        [
            sys.executable,
            "predict.py",
            "--input",
            str(test_path),
            "--output",
            str(out_500),
            "--max-calls",
            "500",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "contacts=400" in proc.stdout
    df_500 = pd.read_csv(out_500)
    assert len(df_500) == 4000
    assert int(df_500["contact"].sum()) <= 400
    # Verify exported rank consistency: min called prob >= max uncalled prob
    assert df_500.loc[df_500["contact"] == 1, "churn_probability"].min() >= df_500.loc[df_500["contact"] == 0, "churn_probability"].max()
