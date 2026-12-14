"""Reproducible CLI inference script for ChurnGuard."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.clean import clean_dataframe
from src.optimize import (
    MAX_CALL_BUDGET,
    select_production_call_list,
    validate_probabilities,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score broadband customer snapshots and output ChurnGuard retention call list."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV shaped like data/test.csv.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write predictions CSV (customer_id,churn_probability,contact).",
    )
    parser.add_argument(
        "--model",
        default="models/best_model.joblib",
        help="Path to saved joblib model artifact (default: models/best_model.joblib).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=MAX_CALL_BUDGET,
        help=f"Requested call budget, hard-capped at {MAX_CALL_BUDGET} globally (default: {MAX_CALL_BUDGET}).",
    )
    return parser.parse_args()


def predict_file(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path = "models/best_model.joblib",
    max_calls: int = MAX_CALL_BUDGET,
) -> pd.DataFrame:
    """Load saved model artifact, score input CSV, optimize call list, and write output CSV."""
    raw_df = pd.read_csv(input_path)
    clean_df = clean_dataframe(raw_df, is_train=False)

    model = joblib.load(model_path)
    raw_probs = validate_probabilities(model.predict_proba(clean_df)[:, 1])
    # Round before ranking/selection so exported ranks and contact decisions stay 100% consistent
    exported_probs = np.round(raw_probs, 6)

    contact = select_production_call_list(exported_probs, requested_max_calls=max_calls)

    out_df = pd.DataFrame(
        {
            "customer_id": raw_df["customer_id"].astype(str),
            "churn_probability": exported_probs,
            "contact": contact.astype(int),
        }
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df


def main() -> None:
    args = parse_args()
    out_df = predict_file(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        max_calls=args.max_calls,
    )
    n_calls = int(out_df["contact"].sum())
    mean_p = float(out_df["churn_probability"].mean())
    print(
        f"Wrote {len(out_df)} predictions to {args.output} | "
        f"contacts={n_calls} | mean_prob={mean_p:.4f}"
    )


if __name__ == "__main__":
    main()
