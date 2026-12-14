"""Out-of-fold probability calibration using strictly matured chronological folds."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.clean import TARGET_COLUMN
from src.evaluate import get_matured_training_mask


class PostHocCalibratedModel(BaseEstimator, ClassifierMixin):
    """Wrap a fitted base estimator with an optional post-hoc probability calibrator."""

    def __init__(self, base_estimator: BaseEstimator, method: str = "none") -> None:
        self.base_estimator = base_estimator
        self.method = method
        self.calibrator_: object | None = None

    def fit_calibrator(self, oof_probs: np.ndarray, oof_y: np.ndarray) -> "PostHocCalibratedModel":
        """Fit Platt (sigmoid) or Isotonic calibrator strictly on earlier OOF predictions."""
        p = np.clip(np.asarray(oof_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(oof_y, dtype=int)
        if self.method == "platt":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, max_iter=1000)
            lr.fit(logits, y)
            self.calibrator_ = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(p, y)
            self.calibrator_ = iso
        elif self.method == "none":
            self.calibrator_ = None
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_p = np.asarray(self.base_estimator.predict_proba(X)[:, 1], dtype=float)
        if self.calibrator_ is None or self.method == "none":
            cal_p = raw_p
        elif self.method == "platt":
            clipped = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
            cal_p = self.calibrator_.predict_proba(logits)[:, 1]
        elif self.method == "isotonic":
            cal_p = self.calibrator_.predict(raw_p)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")

        cal_p = np.clip(cal_p, 0.0, 1.0)
        return np.column_stack([1.0 - cal_p, cal_p])


def collect_matured_oof_predictions(
    estimator_proto: BaseEstimator,
    train_df: pd.DataFrame,
    fold_months: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate out-of-fold probabilities strictly enforcing snapshot + 60d <= val_date."""
    if fold_months is None:
        fold_months = ["2026-04-01", "2026-05-01"]

    oof_p_list: list[np.ndarray] = []
    oof_y_list: list[np.ndarray] = []

    for val_month in fold_months:
        tr_mask = get_matured_training_mask(train_df, val_month)
        va_mask = train_df["snapshot_month"] == val_month
        if int(tr_mask.sum()) == 0 or int(va_mask.sum()) == 0:
            continue
        est = clone(estimator_proto)
        est.fit(train_df.loc[tr_mask], train_df.loc[tr_mask, TARGET_COLUMN].values)
        probs = est.predict_proba(train_df.loc[va_mask])[:, 1]
        oof_p_list.append(probs)
        oof_y_list.append(train_df.loc[va_mask, TARGET_COLUMN].values)

    return np.concatenate(oof_p_list), np.concatenate(oof_y_list)


def plot_reliability_diagram(
    y_true: np.ndarray,
    prob_dict: dict[str, np.ndarray],
    output_path: str,
) -> None:
    """Plot calibration reliability curves on the Jul-Aug out-of-time selection set."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly calibrated")

    for name, probs in prob_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_true, probs)
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2.0, label=f"{name} (Brier={brier:.4f})")

    ax.axvline(0.09375, color="#e67e22", linestyle=":", linewidth=1.6, label="Break-even p=0.0938")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Probability Calibration Reliability (Jul-Aug 2026 OOT Set)")
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
