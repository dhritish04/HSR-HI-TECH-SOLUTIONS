"""Reusable scikit-learn feature engineering and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clean import (
    CATEGORICAL_COLUMNS,
    NOTE_PRESENCE_COLUMN,
    STRUCTURED_NUMERIC_BASE,
    TEXT_COLUMN,
)

CORE_ENGINEERED_NO_CHARGE = [
    "tickets_per_tenure_month",
    "outage_per_ticket",
    "is_new_customer_6m",
    "is_high_friction",
]

CHARGE_FEATURES = [
    "monthly_charge",
    "charge_vs_plan_mean",
    "speed_per_1000_rupees",
    "usage_per_1000_rupees",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Compute domain features using statistics fitted strictly on training data."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        self.plan_charge_means_ = (
            X.groupby("plan_type")["monthly_charge"].mean().to_dict()
        )
        self.global_charge_mean_ = float(X["monthly_charge"].mean())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        plan_mean = (
            out["plan_type"]
            .map(self.plan_charge_means_)
            .fillna(self.global_charge_mean_)
        )
        charge_safe = out["monthly_charge"].replace(0, np.nan)
        plan_safe = plan_mean.replace(0, np.nan)

        out["charge_vs_plan_mean"] = out["monthly_charge"] / plan_safe
        out["speed_per_1000_rupees"] = out["avg_speed_mbps"] / (charge_safe / 1000.0)
        out["usage_per_1000_rupees"] = out["data_usage_gb"] / (charge_safe / 1000.0)
        out["tickets_per_tenure_month"] = out["support_tickets_90d"] / (
            out["tenure_months"].clip(lower=0) + 1.0
        )
        out["outage_per_ticket"] = out["outage_hours_90d"] / (
            out["support_tickets_90d"].clip(lower=0) + 1.0
        )
        out["is_new_customer_6m"] = (out["tenure_months"] <= 6).astype(float)
        out["is_high_friction"] = (
            (out["outage_hours_90d"] >= 5.0) & (out["support_tickets_90d"] >= 2)
        ).astype(float)
        return out


def build_preprocessor(
    *,
    feature_mode: str = "engineered",
    include_raw_charge: bool = True,
    include_note_presence: bool = False,
    include_text: bool = False,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build an unfitted scikit-learn preprocessing Pipeline with independent feature flags.

    Parameters
    ----------
    feature_mode:
        'basic' (raw cleaned structured columns only) or 'engineered'.
    include_raw_charge:
        Whether to include monthly_charge and charge-derived ratio features.
    include_note_presence:
        Whether to include the binary has_ticket_note availability indicator.
    include_text:
        Whether to include TF-IDF features on last_ticket_note.
    scale_numeric:
        Whether to apply StandardScaler after median imputation.
    """
    if feature_mode == "basic":
        num_cols = list(STRUCTURED_NUMERIC_BASE)
        if include_raw_charge:
            num_cols = num_cols + ["monthly_charge"]
    elif feature_mode == "engineered":
        num_cols = list(STRUCTURED_NUMERIC_BASE) + list(CORE_ENGINEERED_NO_CHARGE)
        if include_raw_charge:
            num_cols = num_cols + list(CHARGE_FEATURES)
    else:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")

    if include_note_presence:
        num_cols = num_cols + [NOTE_PRESENCE_COLUMN]

    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: list[tuple[str, object, object]] = [
        ("num", Pipeline(num_steps), num_cols),
        ("cat", cat_pipe, list(CATEGORICAL_COLUMNS)),
    ]

    if include_text:
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=60,
                    lowercase=True,
                ),
                TEXT_COLUMN,
            )
        )

    col_tx = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        [
            ("engineer", FeatureEngineer()),
            ("preprocess", col_tx),
        ]
    )
