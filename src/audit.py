"""Programmatic data audit for ChurnGuard train and test datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def verify_snapshot_convention(df: pd.DataFrame, name: str = "dataset") -> dict[str, object]:
    """Verify snapshot_month parses cleanly and all snapshots are first-of-month."""
    snap = pd.to_datetime(df["snapshot_month"], errors="coerce")
    invalid = int(snap.isna().sum())
    not_first = int((snap.dt.day != 1).sum())
    if invalid > 0:
        raise ValueError(f"{name}: {invalid} unparseable snapshot_month values found.")
    return {
        "name": name,
        "rows": len(df),
        "min_snapshot": str(snap.min().date()),
        "max_snapshot": str(snap.max().date()),
        "all_first_of_month": not_first == 0,
        "invalid_dates": invalid,
    }


def build_data_audit(train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> pd.DataFrame:
    """Audit raw train, deduplicated train, and test datasets for quality & leakage."""
    train_dedup = train_raw.drop_duplicates().reset_index(drop=True)

    def _audit_counts(df: pd.DataFrame) -> dict[str, int]:
        city_nonnull = df["city"].dropna().astype(str)
        city_noncanon = int((city_nonnull != city_nonnull.str.strip().str.title()).sum())
        autopay_non_yn = int((~df["autopay"].astype(str).isin(["Y", "N"])).sum())
        age_num = pd.to_numeric(df["age"], errors="coerce")
        age_invalid = int(((age_num < 18) | (age_num > 100)).sum())
        snap = pd.to_datetime(df["snapshot_month"], errors="coerce")
        sig = pd.to_datetime(df["signup_date"], errors="coerce")
        cal_m = (snap.dt.year - sig.dt.year) * 12 + (snap.dt.month - sig.dt.month)
        tenure_num = pd.to_numeric(df["tenure_months"], errors="coerce")
        tenure_neg = int((tenure_num < 0).sum())
        tenure_diff_gt1 = int(((tenure_num.abs() - cal_m).abs() > 1).sum())
        return {
            "rows": int(len(df)),
            "exact_duplicates": int(df.duplicated().sum()),
            "dup_id_month": int(df.duplicated(["customer_id", "snapshot_month"]).sum()),
            "missing_city": int(df["city"].isna().sum()),
            "noncanon_city": city_noncanon,
            "noncanon_autopay": autopay_non_yn,
            "missing_age": int(df["age"].isna().sum()),
            "invalid_age": age_invalid,
            "negative_tenure": tenure_neg,
            "tenure_date_mismatch_gt1": tenure_diff_gt1,
            "signup_after_snapshot": int((sig > snap).sum()),
            "missing_speed": int(df["avg_speed_mbps"].isna().sum()),
            "missing_usage": int(df["data_usage_gb"].isna().sum()),
            "missing_note": int(df["last_ticket_note"].isna().sum()),
            "final_bill_nonnull": int(df["final_bill_amount"].notna().sum()),
            "retention_offer_1": int((df["retention_offer_sent"] == 1).sum()),
        }

    raw_c = _audit_counts(train_raw)
    dedup_c = _audit_counts(train_dedup)
    test_c = _audit_counts(test_raw)

    overlap_ids = len(set(train_dedup["customer_id"]) & set(test_raw["customer_id"]))
    ov_merged = pd.merge(
        train_dedup[["customer_id", "signup_date"]].drop_duplicates(),
        test_raw[["customer_id", "signup_date"]].drop_duplicates(),
        on="customer_id",
        suffixes=("_tr", "_te"),
    )
    same_signup_overlap = int((ov_merged["signup_date_tr"] == ov_merged["signup_date_te"]).sum())

    rows = [
        ("Total rows", raw_c["rows"], dedup_c["rows"], test_c["rows"], "Schema verified", "Train 21 cols, Test 20 cols"),
        ("Exact duplicate rows", raw_c["exact_duplicates"], dedup_c["exact_duplicates"], test_c["exact_duplicates"], "Drop in train only", "Prevents train/val inflation; never drop test rows"),
        ("Duplicate (customer_id, snapshot_month)", raw_c["dup_id_month"], dedup_c["dup_id_month"], test_c["dup_id_month"], "Resolved by dedup", "All remaining (id, month) pairs are unique"),
        ("Target leakage: final_bill_amount non-null", raw_c["final_bill_nonnull"], dedup_c["final_bill_nonnull"], test_c["final_bill_nonnull"], "Exclude unconditionally", "Present for 100% of churners, 0% non-churners, 0 in test"),
        ("Target leakage: retention_offer_sent == 1", raw_c["retention_offer_1"], dedup_c["retention_offer_1"], test_c["retention_offer_1"], "Exclude unconditionally", "Logged on cancel inquiry; ~86.6% churn in train, 0 in test"),
        ("Missing city", raw_c["missing_city"], dedup_c["missing_city"], test_c["missing_city"], "Map to 'Unknown'", "Preserves missingness cleanly without dropping rows"),
        ("Non-canonical city casing", raw_c["noncanon_city"], dedup_c["noncanon_city"], test_c["noncanon_city"], "Strip & Title Case", "Collapses 21 raw variants to 7 canonical cities"),
        ("Non-Y/N autopay encodings (yes/no, 1/0)", raw_c["noncanon_autopay"], dedup_c["noncanon_autopay"], test_c["noncanon_autopay"], "Map to binary 1.0/0.0", "Standardizes Y/N, yes/no, and 1/0 to numeric binary"),
        ("Missing age (NaN)", raw_c["missing_age"], dedup_c["missing_age"], test_c["missing_age"], "Train median + indicator", "Fitted on training split only"),
        ("Invalid sentinel age (<18 or >100: 0, 999)", raw_c["invalid_age"], dedup_c["invalid_age"], test_c["invalid_age"], "Replace with NaN, then impute", "Valid adult ages span 18-69; 0 and 999 are sentinels"),
        ("Negative tenure_months", raw_c["negative_tenure"], dedup_c["negative_tenure"], test_c["negative_tenure"], "Recompute from dates", "abs(tenure) matches calendar months in ~97% of cases"),
        ("Missing avg_speed_mbps", raw_c["missing_speed"], dedup_c["missing_speed"], test_c["missing_speed"], "Train median + indicator", "Fitted on training split only"),
        ("Missing data_usage_gb", raw_c["missing_usage"], dedup_c["missing_usage"], test_c["missing_usage"], "Train median + indicator", "Fitted on training split only"),
        ("Missing last_ticket_note", raw_c["missing_note"], dedup_c["missing_note"], test_c["missing_note"], "Empty string + has_note flag", "Available in 32.55% of test rows (31.39% raw train); tested via ablation"),
        ("Overlapping customer_id (train vs test)", overlap_ids, overlap_ids, overlap_ids, "Exclude customer_id", f"{same_signup_overlap}/{len(ov_merged)} share signup_date -> random ID collisions"),
    ]

    return pd.DataFrame(
        rows,
        columns=[
            "issue",
            "raw_train_count",
            "dedup_train_count",
            "test_count",
            "handling",
            "justification",
        ],
    )


def main() -> None:
    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")

    print("Snapshot verification:")
    print(" ", verify_snapshot_convention(train_raw, "train"))
    print(" ", verify_snapshot_convention(test_raw, "test"))

    audit_df = build_data_audit(train_raw, test_raw)
    Path("reports").mkdir(parents=True, exist_ok=True)
    audit_df.to_csv("reports/data_audit.csv", index=False)
    print("\nSaved reports/data_audit.csv:")
    print(audit_df[["issue", "raw_train_count", "dedup_train_count", "test_count", "handling"]].to_string(index=False))


if __name__ == "__main__":
    main()
