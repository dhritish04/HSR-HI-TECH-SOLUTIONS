"""Deterministic row-level data cleaning and schema validation for ChurnGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd

LEAKAGE_COLUMNS = ["final_bill_amount", "retention_offer_sent"]
META_COLUMNS = ["customer_id", "snapshot_month", "signup_date"]
TARGET_COLUMN = "churned_next_60d"
TEXT_COLUMN = "last_ticket_note"

REQUIRED_INPUT_COLUMNS = [
    "customer_id",
    "snapshot_month",
    "signup_date",
    "city",
    "age",
    "plan_type",
    "contract_type",
    "monthly_charge",
    "tenure_months",
    "payment_method",
    "autopay",
    "avg_speed_mbps",
    "outage_hours_90d",
    "support_tickets_90d",
    "late_payments_12m",
    "data_usage_gb",
    "days_since_last_login",
]

STRUCTURED_NUMERIC_BASE = [
    "age",
    "tenure_months",
    "autopay",
    "avg_speed_mbps",
    "outage_hours_90d",
    "support_tickets_90d",
    "late_payments_12m",
    "data_usage_gb",
    "days_since_last_login",
]

NOTE_PRESENCE_COLUMN = "has_ticket_note"

CATEGORICAL_COLUMNS = [
    "city",
    "plan_type",
    "contract_type",
    "payment_method",
]

_AUTOPAY_MAP = {
    "y": 1.0,
    "yes": 1.0,
    "1": 1.0,
    "1.0": 1.0,
    "true": 1.0,
    "n": 0.0,
    "no": 0.0,
    "0": 0.0,
    "0.0": 0.0,
    "false": 0.0,
}


def validate_input_schema(df: pd.DataFrame) -> None:
    """Validate required columns exist and snapshot_month parses as valid dates."""
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    snap = pd.to_datetime(df["snapshot_month"], errors="coerce")
    bad_snap = int(snap.isna().sum())
    if bad_snap > 0:
        raise ValueError(f"Found {bad_snap} unparseable snapshot_month values.")


def normalize_city(series: pd.Series) -> pd.Series:
    """Normalize service city names to Title Case and map missing values to 'Unknown'."""
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    cleaned = cleaned.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown", "NAN": "Unknown"})
    return cleaned.str.title()


def normalize_autopay(series: pd.Series) -> pd.Series:
    """Map heterogeneous autopay encodings (Y/N, yes/no, 1/0) to 1.0 / 0.0."""
    return series.astype(str).str.strip().str.lower().map(_AUTOPAY_MAP).astype(float)


def clean_age(series: pd.Series) -> pd.Series:
    """Coerce age to numeric and replace sentinel/out-of-range values (<18 or >100) with NaN."""
    age_num = pd.to_numeric(series, errors="coerce")
    return age_num.where((age_num >= 18) & (age_num <= 100), np.nan)


def fix_tenure_months(df: pd.DataFrame) -> pd.Series:
    """Repair negative or missing tenure_months using snapshot_month - signup_date."""
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    snap = pd.to_datetime(df["snapshot_month"], errors="coerce")
    sig = pd.to_datetime(df["signup_date"], errors="coerce")
    calc_months = ((snap.dt.year - sig.dt.year) * 12 + (snap.dt.month - sig.dt.month)).clip(lower=0)

    needs_fix = tenure.isna() | (tenure < 0)
    fixed = tenure.where(~needs_fix, calc_months)
    still_bad = fixed.isna() | (fixed < 0)
    fixed = fixed.where(~still_bad, tenure.abs())
    return fixed.astype(float)


def clean_dataframe(df: pd.DataFrame, *, is_train: bool = False) -> pd.DataFrame:
    """Apply stateless row-level data audit fixes and unconditionally drop leakage columns.

    Parameters
    ----------
    df:
        Input DataFrame conforming to train.csv or test.csv schema.
    is_train:
        If True, drops exact duplicate rows. Must remain False during inference so
        all rows are preserved in original order.
    """
    validate_input_schema(df)
    out = df.copy()

    if is_train:
        out = out.drop_duplicates().reset_index(drop=True)

    # Unconditionally exclude post-event / target leakage columns
    drop_leak = [c for c in LEAKAGE_COLUMNS if c in out.columns]
    if drop_leak:
        out = out.drop(columns=drop_leak)

    out["city"] = normalize_city(out["city"])
    for col in ["plan_type", "contract_type", "payment_method"]:
        out[col] = (
            out[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
        )

    out["autopay"] = normalize_autopay(out["autopay"])
    out["age"] = clean_age(out["age"])
    out["tenure_months"] = fix_tenure_months(out)

    non_neg_cols = [
        "monthly_charge",
        "avg_speed_mbps",
        "outage_hours_90d",
        "support_tickets_90d",
        "late_payments_12m",
        "data_usage_gb",
        "days_since_last_login",
    ]
    for col in non_neg_cols:
        vals = pd.to_numeric(out[col], errors="coerce")
        out[col] = vals.where(vals >= 0, np.nan)

    if TEXT_COLUMN in out.columns:
        note = out[TEXT_COLUMN]
        is_present = note.notna() & (note.astype(str).str.strip() != "")
        out["has_ticket_note"] = is_present.astype(float)
        out[TEXT_COLUMN] = note.fillna("").astype(str).str.strip()
    else:
        out["has_ticket_note"] = 0.0
        out[TEXT_COLUMN] = ""

    return out
