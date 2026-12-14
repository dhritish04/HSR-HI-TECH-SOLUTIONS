"""Train, evaluate, calibrate, and save ChurnGuard models under 60-day maturation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.calibrate import (
    PostHocCalibratedModel,
    collect_matured_oof_predictions,
    plot_reliability_diagram,
)
from src.clean import TARGET_COLUMN, clean_dataframe
from src.evaluate import evaluate_model, get_matured_training_mask
from src.features import build_preprocessor
from src.optimize import MAX_CALL_BUDGET

SEED = 42
OOT_VAL_SCORING_DATE = "2026-07-01"
TEST_SCORING_DATE = "2026-09-01"
OOT_CALL_FRACTION = 0.10


def _build_candidate_specs() -> list[dict[str, object]]:
    """Define baseline, 3-way ticket-note ablations, charge ablations, and tree models."""
    return [
        {
            "experiment_id": "exp_01_baseline_logreg",
            "model_family": "LogisticRegression",
            "description": "Simple baseline (basic cleaned structured features, note-free)",
            "feature_mode": "basic",
            "include_raw_charge": True,
            "include_note_presence": False,
            "include_text": False,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
        },
        # --- Controlled 3-way ticket-note ablation (engineered, shift-robust: no raw charge) ---
        {
            "experiment_id": "exp_ablation_A_note_free",
            "model_family": "LogisticRegression",
            "description": "Ablation A: Completely note-free (engineered, no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": False,
            "include_text": False,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        },
        {
            "experiment_id": "exp_ablation_B_note_presence_only",
            "model_family": "LogisticRegression",
            "description": "Ablation B: Note presence indicator only (engineered, no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": True,
            "include_text": False,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        },
        {
            "experiment_id": "exp_06_logreg_notes_shift_robust",
            "model_family": "LogisticRegression",
            "description": "Ablation C (Final): Full ticket features (presence + TF-IDF, no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": True,
            "include_text": True,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        },
        # --- Raw-charge ablation counterparts holding ticket features fixed ---
        {
            "experiment_id": "exp_ablation_A_with_charge",
            "model_family": "LogisticRegression",
            "description": "Note-free + raw charge (charge-shift comparison for Ablation A)",
            "feature_mode": "engineered",
            "include_raw_charge": True,
            "include_note_presence": False,
            "include_text": False,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        },
        {
            "experiment_id": "exp_02_logreg_presence_with_charge",
            "model_family": "LogisticRegression",
            "description": "Note presence only + raw charge (charge-shift comparison for Ablation B)",
            "feature_mode": "engineered",
            "include_raw_charge": True,
            "include_note_presence": True,
            "include_text": False,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        },
        {
            "experiment_id": "exp_05_logreg_with_notes",
            "model_family": "LogisticRegression",
            "description": "Full ticket features + raw charge (charge-shift comparison for Ablation C)",
            "feature_mode": "engineered",
            "include_raw_charge": True,
            "include_note_presence": True,
            "include_text": True,
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        },
        # --- Stronger tree candidates (note-free vs full ticket features) ---
        {
            "experiment_id": "exp_03_lgbm_note_free",
            "model_family": "LightGBM",
            "description": "LightGBM completely note-free (engineered, no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": False,
            "include_text": False,
            "scale_numeric": False,
            "estimator": LGBMClassifier(
                n_estimators=250,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=5,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=2.0,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED,
                verbose=-1,
            ),
        },
        {
            "experiment_id": "exp_04_xgb_note_free",
            "model_family": "XGBoost",
            "description": "XGBoost completely note-free (engineered, no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": False,
            "include_text": False,
            "scale_numeric": False,
            "estimator": XGBClassifier(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=1,
            ),
        },
        {
            "experiment_id": "exp_07_lgbm_with_notes",
            "model_family": "LightGBM",
            "description": "LightGBM + full ticket features (with raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": True,
            "include_note_presence": True,
            "include_text": True,
            "scale_numeric": False,
            "estimator": LGBMClassifier(
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=5,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=2.0,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED,
                verbose=-1,
            ),
        },
        {
            "experiment_id": "exp_08_lgbm_notes_shift_robust",
            "model_family": "LightGBM",
            "description": "LightGBM + full ticket features (no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": True,
            "include_text": True,
            "scale_numeric": False,
            "estimator": LGBMClassifier(
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=5,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=2.0,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED,
                verbose=-1,
            ),
        },
        {
            "experiment_id": "exp_09_xgb_notes_shift_robust",
            "model_family": "XGBoost",
            "description": "XGBoost + full ticket features (no raw charge)",
            "feature_mode": "engineered",
            "include_raw_charge": False,
            "include_note_presence": True,
            "include_text": True,
            "scale_numeric": False,
            "estimator": XGBClassifier(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=1,
            ),
        },
    ]


def _make_pipeline(spec: dict[str, object]) -> Pipeline:
    prep = build_preprocessor(
        feature_mode=str(spec["feature_mode"]),
        include_raw_charge=bool(spec["include_raw_charge"]),
        include_note_presence=bool(spec["include_note_presence"]),
        include_text=bool(spec["include_text"]),
        scale_numeric=bool(spec["scale_numeric"]),
    )
    return Pipeline([("prep", prep), ("clf", clone(spec["estimator"]))])


def run_training() -> None:
    np.random.seed(SEED)
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")
    df = clean_dataframe(train_raw, is_train=True)
    test_clean = clean_dataframe(test_raw, is_train=False)

    test_note_rate = float((test_clean["has_ticket_note"] == 1.0).mean())
    train_note_rate = float((df["has_ticket_note"] == 1.0).mean())
    print(
        f"Ticket note presence -> Train dedup: {train_note_rate:.2%} | Test: {test_note_rate:.2%} "
        "(snapshot presence observed; per-ticket timestamps unavailable)."
    )

    # Retrospective OOT model-selection split enforcing snapshot + 60d <= 2026-07-01
    oot_train_mask = get_matured_training_mask(df, OOT_VAL_SCORING_DATE)
    oot_val_mask = df["snapshot_month"] >= OOT_VAL_SCORING_DATE
    gap_mask = (~oot_train_mask) & (~oot_val_mask)

    tr_oot = df.loc[oot_train_mask].reset_index(drop=True)
    va_oot = df.loc[oot_val_mask].reset_index(drop=True)
    y_tr_oot = tr_oot[TARGET_COLUMN].values
    y_va_oot = va_oot[TARGET_COLUMN].values

    val_budget_10pct = int(round(OOT_CALL_FRACTION * len(va_oot)))  # 308 for 3,077 rows
    print(
        f"Retrospective OOT Model-Selection Split -> Train (matured Jan-May): {len(tr_oot)} | "
        f"Gap (Jun): {int(gap_mask.sum())} | Selection Val (Jul-Aug): {len(va_oot)} "
        f"(churn={y_va_oot.mean():.4f}, 10% budget={val_budget_10pct} calls)"
    )

    specs = _build_candidate_specs()
    experiment_rows: list[dict[str, object]] = []
    fitted_oot_pipelines: dict[str, Pipeline] = {}

    for spec in specs:
        exp_id = str(spec["experiment_id"])
        pipe = _make_pipeline(spec)
        t0 = time.perf_counter()
        pipe.fit(tr_oot, y_tr_oot)
        train_sec = time.perf_counter() - t0

        probs = pipe.predict_proba(va_oot)[:, 1]
        m_10 = evaluate_model(y_va_oot, probs, max_calls=val_budget_10pct)
        m_400 = evaluate_model(y_va_oot, probs, max_calls=MAX_CALL_BUDGET)
        test_mean_p = float(pipe.predict_proba(test_clean)[:, 1].mean())

        fitted_oot_pipelines[exp_id] = pipe

        experiment_rows.append(
            {
                "experiment_id": exp_id,
                "model_family": spec["model_family"],
                "description": spec["description"],
                "evaluation_set": "Jul-Aug 2026 Retrospective OOT Model-Selection Set",
                "train_window": "2026-01-01..2026-05-01 (n=7487, 60d matured)",
                "include_raw_charge": spec["include_raw_charge"],
                "include_note_presence": spec["include_note_presence"],
                "include_text": spec["include_text"],
                "calibration": "none",
                "roc_auc": round(m_10["roc_auc"], 4),
                "pr_auc": round(m_10["pr_auc"], 4),
                "brier_score": round(m_10["brier_score"], 4),
                "accuracy_at_0_5": round(m_10["accuracy_at_0_5"], 4),
                "calls_made_10pct": int(m_10["calls_made"]),
                "precision_at_10pct": round(m_10["precision_at_k"], 4),
                "recall_at_10pct": round(m_10["recall_at_k"], 4),
                "expected_net_10pct_inr": round(m_10["expected_net_inr"], 2),
                "label_net_10pct_inr": round(m_10["label_net_inr"], 2),
                "random_net_10pct_inr": round(m_10["random_net_inr"], 2),
                "lift_vs_random_10pct_inr": round(m_10["lift_vs_random_inr"], 2),
                "label_net_400_sens_inr": round(m_400["label_net_inr"], 2),
                "precision_at_400_sens": round(m_400["precision_at_k"], 4),
                "oot_mean_pred_p": round(float(probs.mean()), 4),
                "test_mean_pred_p": round(test_mean_p, 4),
                "train_seconds": round(train_sec, 3),
            }
        )

    exp_df = pd.DataFrame(experiment_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    exp_df.to_csv("reports/experiments.csv", index=False)

    print("\n=== RETROSPECTIVE OOT MODEL-SELECTION RESULTS (JUL-AUG 2026, K=308) ===")
    cols_show = [
        "experiment_id", "include_note_presence", "include_text", "include_raw_charge",
        "roc_auc", "pr_auc", "brier_score", "precision_at_10pct", "label_net_10pct_inr", "test_mean_pred_p",
    ]
    print(exp_df[cols_show].to_string(index=False))

    # Controlled 3-way ticket-note ablation printout
    ablation_ids = [
        "exp_ablation_A_note_free",
        "exp_ablation_B_note_presence_only",
        "exp_06_logreg_notes_shift_robust",
    ]
    print("\n=== CONTROLLED 3-WAY SUPPORT-TICKET ABLATION (LOGREG, NO RAW CHARGE) ===")
    print(exp_df[exp_df["experiment_id"].isin(ablation_ids)].sort_values("pr_auc")[cols_show].to_string(index=False))

    # Select best shift-robust candidate on OOT selection set
    top_pr = float(exp_df.iloc[0]["pr_auc"])
    robust_cands = exp_df[(~exp_df["include_raw_charge"]) & (exp_df["pr_auc"] >= top_pr - 0.002)]
    best_exp_id = str(robust_cands.iloc[0]["experiment_id"]) if len(robust_cands) > 0 else str(exp_df.iloc[0]["experiment_id"])
    best_spec = next(s for s in specs if s["experiment_id"] == best_exp_id)
    print(f"\nSelected architecture on Jul-Aug OOT selection set: {best_exp_id}")

    # Earlier-OOF calibration check (Apr-May within Jan-May, completely separated from Jul-Aug)
    oof_p, oof_y = collect_matured_oof_predictions(
        _make_pipeline(best_spec),
        tr_oot,
        fold_months=["2026-04-01", "2026-05-01"],
    )
    print(f"Collected {len(oof_y)} strictly matured OOF rows (Apr-May 2026) for calibration fitting.")

    base_oot = fitted_oot_pipelines[best_exp_id]
    cal_results: list[dict[str, object]] = []
    cal_probs_plot: dict[str, np.ndarray] = {}

    for method in ["none", "platt", "isotonic"]:
        wrapped = PostHocCalibratedModel(base_oot, method=method)
        wrapped.fit_calibrator(oof_p, oof_y)
        p_cal = wrapped.predict_proba(va_oot)[:, 1]
        m_cal = evaluate_model(y_va_oot, p_cal, max_calls=val_budget_10pct)
        cal_probs_plot[f"{best_exp_id} ({method})"] = p_cal
        cal_results.append(
            {
                "experiment_id": best_exp_id,
                "calibration": method,
                "roc_auc": round(m_cal["roc_auc"], 4),
                "pr_auc": round(m_cal["pr_auc"], 4),
                "brier_score": round(m_cal["brier_score"], 4),
                "calls_made_10pct": int(m_cal["calls_made"]),
                "precision_at_10pct": round(m_cal["precision_at_k"], 4),
                "expected_net_10pct_inr": round(m_cal["expected_net_inr"], 2),
                "label_net_10pct_inr": round(m_cal["label_net_inr"], 2),
            }
        )

    cal_df = pd.DataFrame(cal_results)
    print("\n=== CALIBRATION COMPARISON ON JUL-AUG OOT SELECTION SET ===")
    print(cal_df.to_string(index=False))
    plot_reliability_diagram(y_va_oot, cal_probs_plot, "reports/figures/07_calibration_reliability.png")

    uncal_row = cal_df[cal_df["calibration"] == "none"].iloc[0]
    best_cal_method = "none"
    best_brier = float(uncal_row["brier_score"])
    for _, row in cal_df[cal_df["calibration"] != "none"].iterrows():
        if (
            float(row["brier_score"]) < best_brier - 1e-4
            and float(row["label_net_10pct_inr"]) >= float(uncal_row["label_net_10pct_inr"])
        ):
            best_brier = float(row["brier_score"])
            best_cal_method = str(row["calibration"])
    print(f"Final calibration decision: '{best_cal_method}'")

    # --- July-only selection sensitivity analysis (Jul outcomes mature Aug 30 <= Sep 1) ---
    jul_df = df[df["snapshot_month"] == "2026-07-01"].reset_index(drop=True)
    aug_df = df[df["snapshot_month"] == "2026-08-01"].reset_index(drop=True)
    jul_budget = int(round(OOT_CALL_FRACTION * len(jul_df)))
    aug_budget = int(round(OOT_CALL_FRACTION * len(aug_df)))

    sens_ids = [
        "exp_ablation_A_note_free",
        "exp_ablation_B_note_presence_only",
        "exp_06_logreg_notes_shift_robust",
        "exp_08_lgbm_notes_shift_robust",
        "exp_09_xgb_notes_shift_robust",
    ]
    sens_rows: list[dict[str, object]] = []
    for eid in sens_ids:
        p_jul = fitted_oot_pipelines[eid].predict_proba(jul_df)[:, 1]
        p_aug = fitted_oot_pipelines[eid].predict_proba(aug_df)[:, 1]
        mj = evaluate_model(jul_df[TARGET_COLUMN].values, p_jul, max_calls=jul_budget)
        ma = evaluate_model(aug_df[TARGET_COLUMN].values, p_aug, max_calls=aug_budget)
        sens_rows.append(
            {
                "experiment_id": eid,
                "jul_rows": len(jul_df),
                "jul_budget_10pct": jul_budget,
                "jul_roc_auc": round(mj["roc_auc"], 4),
                "jul_pr_auc": round(mj["pr_auc"], 4),
                "jul_brier": round(mj["brier_score"], 4),
                "jul_prec_at_10pct": round(mj["precision_at_k"], 4),
                "jul_label_net_inr": round(mj["label_net_inr"], 2),
                "aug_rows": len(aug_df),
                "aug_budget_10pct": aug_budget,
                "aug_roc_auc": round(ma["roc_auc"], 4),
                "aug_pr_auc": round(ma["pr_auc"], 4),
                "aug_brier": round(ma["brier_score"], 4),
                "aug_prec_at_10pct": round(ma["precision_at_k"], 4),
                "aug_label_net_inr": round(ma["label_net_inr"], 2),
            }
        )
    sens_df = pd.DataFrame(sens_rows).sort_values("jul_pr_auc", ascending=False).reset_index(drop=True)
    sens_df.to_csv("reports/july_sensitivity.csv", index=False)
    print("\n=== JULY-ONLY SELECTION SENSITIVITY (+ RETROSPECTIVE AUGUST CHECK) ===")
    print(sens_df[["experiment_id", "jul_roc_auc", "jul_pr_auc", "jul_prec_at_10pct", "aug_roc_auc", "aug_pr_auc", "aug_prec_at_10pct"]].to_string(index=False))

    # Save concise model_results.csv (baseline, 3-way ablation, and stronger tree families)
    summary_ids = [
        "exp_01_baseline_logreg",
        "exp_ablation_A_note_free",
        "exp_ablation_B_note_presence_only",
        "exp_03_lgbm_note_free",
        "exp_04_xgb_note_free",
        "exp_08_lgbm_notes_shift_robust",
        "exp_09_xgb_notes_shift_robust",
        best_exp_id,
    ]
    seen: set[str] = set()
    ordered_ids = [x for x in summary_ids if not (x in seen or seen.add(x))]
    model_results = exp_df[exp_df["experiment_id"].isin(ordered_ids)].copy()
    model_results.to_csv("reports/model_results.csv", index=False)

    # Save git-ignored OOT validation predictions for downstream curve/segment analysis
    final_oot_wrapped = PostHocCalibratedModel(base_oot, method=best_cal_method).fit_calibrator(oof_p, oof_y)
    oot_val_preds = va_oot[["customer_id", "snapshot_month", "city", "age", "plan_type", "contract_type", TARGET_COLUMN]].copy()
    oot_val_preds["churn_probability"] = final_oot_wrapped.predict_proba(va_oot)[:, 1]
    joblib.dump(oot_val_preds, "models/oot_val_predictions.joblib")

    # Fit final production model on all snapshots matured by 2026-09-01 (Jan-Jul 2026, n=10,456)
    final_train_mask = get_matured_training_mask(df, TEST_SCORING_DATE)
    final_train_df = df.loc[final_train_mask].reset_index(drop=True)
    final_base_pipe = _make_pipeline(best_spec)
    final_base_pipe.fit(final_train_df, final_train_df[TARGET_COLUMN].values)

    if best_cal_method != "none":
        oof_p_fin, oof_y_fin = collect_matured_oof_predictions(
            _make_pipeline(best_spec),
            final_train_df,
            fold_months=["2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"],
        )
        final_model = PostHocCalibratedModel(final_base_pipe, method=best_cal_method).fit_calibrator(oof_p_fin, oof_y_fin)
    else:
        final_model = PostHocCalibratedModel(final_base_pipe, method="none")

    artifact_path = Path("models/best_model.joblib")
    joblib.dump(final_model, artifact_path, compress=3)
    size_mb = artifact_path.stat().st_size / (1024 * 1024)

    metadata = {
        "selected_experiment_id": best_exp_id,
        "model_family": best_spec["model_family"],
        "description": best_spec["description"],
        "include_raw_charge": best_spec["include_raw_charge"],
        "include_note_presence": best_spec["include_note_presence"],
        "include_text": best_spec["include_text"],
        "calibration_method": best_cal_method,
        "seed": SEED,
        "final_scoring_cutoff": TEST_SCORING_DATE,
        "final_train_months": sorted(final_train_df["snapshot_month"].unique().tolist()),
        "final_train_rows": int(len(final_train_df)),
        "oot_selection_protocol": "Retrospective offline OOT model selection on Jul-Aug 2026 (August labels mature Sep 30; final fit uses Jan-Jul matured by Sep 1).",
        "oot_selection_months": ["2026-07-01", "2026-08-01"],
        "oot_selection_rows": int(len(va_oot)),
        "july_sensitivity_winner": str(sens_df.iloc[0]["experiment_id"]),
        "artifact_size_mb": round(size_mb, 4),
        "oot_metrics": cal_df[cal_df["calibration"] == best_cal_method].iloc[0].to_dict(),
        "calibration_comparison": cal_results,
    }
    Path("models/model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved {artifact_path} ({size_mb:.4f} MB) trained on Jan-Jul ({len(final_train_df)} matured rows).")


if __name__ == "__main__":
    run_training()
