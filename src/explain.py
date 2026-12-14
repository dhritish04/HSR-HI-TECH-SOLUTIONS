"""Explainability, business value curve, segment check, and individual call explanations."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.clean import TARGET_COLUMN, clean_dataframe
from src.evaluate import get_matured_training_mask
from src.optimize import (
    MAX_CALL_BUDGET,
    expected_random_net_value,
    net_value_curve,
    select_call_list,
)

SEED = 42


def _extract_feature_contributions(
    fitted_model: object,
    train_ref_clean: pd.DataFrame,
    target_rows_clean: pd.DataFrame,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute exact centered linear log-odds contributions for each transformed feature."""
    base_pipe = fitted_model.base_estimator
    prep = base_pipe.named_steps["prep"]
    clf = base_pipe.named_steps["clf"]

    X_ref = prep.transform(train_ref_clean)
    X_target = prep.transform(target_rows_clean)
    feat_names = list(prep.named_steps["preprocess"].get_feature_names_out())

    mean_ref = np.mean(X_ref, axis=0)
    coefs = clf.coef_[0]
    contribs = (X_target - mean_ref) * coefs
    return feat_names, contribs, X_target


def _pretty_feature_label(feat_name: str, raw_row: pd.Series) -> str:
    """Convert transformed feature names into readable labels with observed row values."""
    if feat_name.startswith("num__missingindicator_"):
        col = feat_name.replace("num__missingindicator_", "")
        return f"Missing {col}"
    if feat_name == "num__has_ticket_note":
        val = int(raw_row.get("has_ticket_note", 0))
        return f"has_ticket_note = {val} (note presence)"
    if feat_name.startswith("num__"):
        col = feat_name.replace("num__", "")
        val = raw_row.get(col, "")
        if pd.notna(val) and val != "":
            return f"{col} = {val}"
        return col
    if feat_name.startswith("cat__"):
        rest = feat_name.replace("cat__", "")
        for prefix in ("contract_type_", "plan_type_", "payment_method_", "city_"):
            if rest.startswith(prefix):
                col = prefix[:-1]
                return f"{col} = {raw_row.get(col, rest[len(prefix):])}"
        return rest
    if feat_name.startswith("text__"):
        tok = feat_name.replace("text__", "")
        return f"ticket note mentions '{tok}'"
    return feat_name


def _suggest_retention_action(raw_row: pd.Series) -> str:
    """Return a heuristic outreach focus (not proven causal intervention)."""
    note = str(raw_row.get("last_ticket_note", "")).lower()
    if "moving" in note:
        return "Offer zero-fee relocation transfer or temporary pause option if moving within service footprint."
    if "speed" in note or "disconnect" in note or float(raw_row.get("outage_hours_90d", 0) or 0) >= 6:
        return "Lead with proactive line diagnostics / router check and service-credit discount for recent instability."
    if "competitor" in note or "billing" in note or str(raw_row.get("contract_type", "")) == "month-to-month":
        return "Offer targeted multi-month loyalty discount and annual-plan price lock."
    return "Offer personalized retention discount and autopay/plan-fit review."


def _joint_permutation_importance_pr_auc(
    fitted_pipe: object,
    val_df: pd.DataFrame,
    y_val: np.ndarray,
    eval_cols: list[str],
    *,
    n_repeats: int = 10,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute OOT PR-AUC drop when permuting each raw column.

    For ``last_ticket_note``, jointly permutes ``last_ticket_note`` and recomputes
    ``has_ticket_note`` so both note presence and text content are permuted together.
    """
    rng = np.random.default_rng(seed)
    base_pr = float(average_precision_score(y_val, fitted_pipe.predict_proba(val_df)[:, 1]))

    rows = []
    for col in eval_cols:
        drops = []
        for _ in range(n_repeats):
            perm_df = val_df.copy()
            perm_idx = rng.permutation(len(val_df))
            perm_df[col] = val_df[col].iloc[perm_idx].to_numpy()
            if col == "last_ticket_note":
                perm_df["has_ticket_note"] = val_df["has_ticket_note"].iloc[perm_idx].to_numpy()
            perm_pr = float(average_precision_score(y_val, fitted_pipe.predict_proba(perm_df)[:, 1]))
            drops.append(base_pr - perm_pr)
        rows.append(
            {
                "feature": col,
                "pr_auc_drop_mean": float(np.mean(drops)),
                "pr_auc_drop_std": float(np.std(drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("pr_auc_drop_mean", ascending=True)


def run_explainability() -> None:
    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")
    preds_df = pd.read_csv("predictions.csv")

    train_clean = clean_dataframe(train_raw, is_train=True)
    test_clean = clean_dataframe(test_raw, is_train=False)
    oot_val_df = joblib.load("models/oot_val_predictions.joblib")
    best_model = joblib.load("models/best_model.joblib")

    # 1. Business Net Value Curve on Jul-Aug OOT Selection Set
    y_oot = oot_val_df[TARGET_COLUMN].values
    p_oot = oot_val_df["churn_probability"].values
    curve_df = net_value_curve(y_oot, p_oot, max_k=600, step=20)

    k10 = int(round(0.10 * len(oot_val_df)))  # 308
    c10 = select_call_list(p_oot, max_calls=k10)
    lbl_net_10 = float((y_oot * c10).sum() * 3200.0 - c10.sum() * 300.0)
    exp_net_10 = float(np.sum(c10 * (3200.0 * p_oot - 300.0)))
    rnd_net_10 = expected_random_net_value(float(y_oot.mean()), k10)

    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    ax.plot(curve_df["k_calls"], curve_df["expected_net_inr"] / 1000.0, label="Expected Net Value (Model Probabilities)", linewidth=2.2, color="#1f77b4")
    ax.plot(curve_df["k_calls"], curve_df["label_net_inr"] / 1000.0, label="Label-Conditioned Net Value (Jul-Aug OOT)", linewidth=2.2, color="#2ca02c")
    ax.plot(curve_df["k_calls"], curve_df["random_net_inr"] / 1000.0, label="Random Calling Benchmark", linestyle="--", linewidth=1.8, color="#7f7f7f")
    ax.axvspan(MAX_CALL_BUDGET, 600, color="#f2f3f4", alpha=0.85, label="Hypothetical Sensitivity (>400 Budget Cap)")
    ax.axvline(k10, color="#d62728", linestyle=":", linewidth=1.8, label=f"10% Equal-Proportion OOT Policy (K={k10}, Net=INR {lbl_net_10:,.0f})")
    ax.axvline(MAX_CALL_BUDGET, color="#8e44ad", linestyle="-.", linewidth=1.4, label="Hard Global Test Budget Cap (K=400)")
    ax.scatter([k10], [lbl_net_10 / 1000.0], color="#d62728", zorder=5, s=55)
    ax.set_xlabel("Number of Retention Calls (K)")
    ax.set_ylabel("Net Value (INR Thousands)")
    ax.set_title("Retention Call-List Net Value vs Call Budget (Jul-Aug 2026 OOT Set)")
    ax.set_xlim(0, 600)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("reports/figures/08_net_value_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Global Feature Drivers: Joint OOT Permutation Importance on Jan-May Trained Pipeline
    oot_va_clean = train_clean[train_clean["snapshot_month"] >= "2026-07-01"].reset_index(drop=True)
    oot_tr_clean = train_clean.loc[get_matured_training_mask(train_clean, "2026-07-01")].reset_index(drop=True)
    oot_pipe_for_perm = clone(best_model.base_estimator)
    oot_pipe_for_perm.fit(oot_tr_clean, oot_tr_clean[TARGET_COLUMN].values)

    eval_cols = [
        "city", "age", "plan_type", "contract_type", "monthly_charge",
        "tenure_months", "payment_method", "autopay", "avg_speed_mbps",
        "outage_hours_90d", "support_tickets_90d", "late_payments_12m",
        "data_usage_gb", "days_since_last_login", "last_ticket_note",
    ]
    perm_df = _joint_permutation_importance_pr_auc(
        oot_pipe_for_perm, oot_va_clean, y_oot, eval_cols, n_repeats=10, seed=SEED
    )

    fin_train_clean = train_clean.loc[get_matured_training_mask(train_clean, "2026-09-01")].reset_index(drop=True)
    feat_names, _, _ = _extract_feature_contributions(best_model, fin_train_clean, test_clean.head(5))
    coefs = best_model.base_estimator.named_steps["clf"].coef_[0]
    coef_df = (
        pd.DataFrame({"feature": feat_names, "coef": coefs, "abs_coef": np.abs(coefs)})
        .loc[lambda d: ~d["feature"].str.startswith("text__")]
        .sort_values("abs_coef", ascending=False)
        .head(14)
        .sort_values("coef")
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    axes[0].barh(perm_df["feature"], perm_df["pr_auc_drop_mean"], xerr=perm_df["pr_auc_drop_std"], color="#2b5c8f")
    axes[0].set_title("Global Raw-Column Importance (OOT PR-AUC Drop;\nlast_ticket_note jointly permutes presence + text)")
    axes[0].set_xlabel("Mean PR-AUC Drop on Jul-Aug OOT (Jan-May Fit)")

    c_colors = ["#c0392b" if c > 0 else "#16a085" for c in coef_df["coef"]]
    axes[1].barh(coef_df["feature"], coef_df["coef"], color=c_colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Top Structured Log-Odds Drivers (Final Jan-Jul Model)")
    axes[1].set_xlabel("Logistic Regression Log-Odds Weight (+ increases churn)")
    plt.tight_layout()
    plt.savefig("reports/figures/09_global_drivers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Explain 3 Distinct Real Customers from Final predictions.csv (contact == 1)
    merged_test = test_raw.merge(preds_df, on="customer_id", how="inner")
    called_test = merged_test[merged_test["contact"] == 1].sort_values("churn_probability", ascending=False).reset_index(drop=True)

    with_note = called_test[called_test["last_ticket_note"].notna()]
    without_note = called_test[called_test["last_ticket_note"].isna()]
    mid_call = called_test.iloc[min(180, len(called_test) - 1)]

    chosen_ids: list[str] = []
    if len(with_note) > 0:
        chosen_ids.append(str(with_note.iloc[0]["customer_id"]))
    if len(without_note) > 0:
        chosen_ids.append(str(without_note.iloc[0]["customer_id"]))
    if str(mid_call["customer_id"]) not in chosen_ids:
        chosen_ids.append(str(mid_call["customer_id"]))
    for cid in called_test["customer_id"]:
        if len(chosen_ids) >= 3:
            break
        if str(cid) not in chosen_ids:
            chosen_ids.append(str(cid))

    sel_raw = test_raw[test_raw["customer_id"].isin(chosen_ids)].copy()
    sel_raw = sel_raw.set_index("customer_id").loc[chosen_ids].reset_index()
    sel_clean = clean_dataframe(sel_raw, is_train=False)
    sel_probs = np.round(best_model.predict_proba(sel_clean)[:, 1], 6)
    feat_names_c, contribs, _ = _extract_feature_contributions(best_model, fin_train_clean, sel_clean)

    explanations = []
    for i, cid in enumerate(chosen_ids):
        row_raw = sel_raw.iloc[i]
        row_clean = sel_clean.iloc[i]
        row_c = contribs[i]

        # Keep note presence (has_ticket_note) separate from semantic TF-IDF text contribution
        grouped: dict[str, float] = {}
        has_note = float(row_clean.get("has_ticket_note", 0.0)) == 1.0
        for j, fname in enumerate(feat_names_c):
            val_c = float(row_c[j])
            if fname.startswith("text__"):
                if not has_note:
                    continue
                note_val = str(row_raw.get("last_ticket_note", ""))
                key = f"last_ticket_note text ('{note_val}')"
                grouped[key] = grouped.get(key, 0.0) + val_c
            else:
                label = _pretty_feature_label(fname, row_clean)
                grouped[label] = grouped.get(label, 0.0) + val_c

        top_pos = [
            {"driver": k, "log_odds_contrib": round(v, 3)}
            for k, v in sorted(grouped.items(), key=lambda kv: -kv[1])
            if v > 0.05
        ][:5]

        prob = float(sel_probs[i])
        exp_val = 3200.0 * prob - 300.0
        driver_phrases = "; ".join(f"{d['driver']} ({d['log_odds_contrib']:+.2f})" for d in top_pos)
        summary = (
            f"Customer {cid} ({row_clean['city']}, {row_clean['plan_type']} / {row_clean['contract_type']}, "
            f"tenure {int(row_clean['tenure_months'])}m) has a predicted 60-day churn risk of {prob:.1%} "
            f"(model-estimated expected net value INR {exp_val:,.0f}). Top model risk attributions (log-odds): "
            f"{driver_phrases}. Suggested outreach: {_suggest_retention_action(row_raw)} "
            "(Note: attributions reflect statistical associations in historical snapshots, not proven causal effects.)"
        )
        explanations.append(
            {
                "customer_id": cid,
                "snapshot_month": str(row_raw["snapshot_month"]),
                "churn_probability": round(prob, 6),
                "expected_net_value_inr": round(exp_val, 2),
                "plan_type": str(row_clean["plan_type"]),
                "contract_type": str(row_clean["contract_type"]),
                "city": str(row_clean["city"]),
                "in_final_contact_list": True,
                "top_risk_attributions": top_pos,
                "plain_english_explanation": summary,
            }
        )

    Path("reports/customer_explanations.json").write_text(
        json.dumps(explanations, indent=2), encoding="utf-8"
    )

    # 4. Segment Check across City and Age Buckets (Jul-Aug OOT Selection Set)
    seg_df = oot_val_df.copy()
    seg_df["age_group"] = pd.cut(
        seg_df["age"],
        bins=[17, 29, 44, 100],
        labels=["18-29", "30-44", "45+"],
    ).astype(str).replace({"nan": "Missing"})

    seg_rows = []
    for dim, col in [("city", "city"), ("age_group", "age_group")]:
        for val, grp in seg_df.groupby(col, observed=False):
            y_g = grp[TARGET_COLUMN].values
            p_g = grp["churn_probability"].values
            roc = float(roc_auc_score(y_g, p_g)) if len(np.unique(y_g)) > 1 else np.nan
            pr = float(average_precision_score(y_g, p_g)) if len(np.unique(y_g)) > 1 else np.nan
            seg_rows.append(
                {
                    "segment_dim": dim,
                    "segment_value": str(val),
                    "n_rows": int(len(grp)),
                    "n_churners": int(y_g.sum()),
                    "observed_churn_rate": round(float(y_g.mean()), 4),
                    "mean_pred_prob": round(float(p_g.mean()), 4),
                    "roc_auc": round(roc, 4) if pd.notna(roc) else np.nan,
                    "pr_auc": round(pr, 4) if pd.notna(pr) else np.nan,
                    "brier_score": round(float(brier_score_loss(y_g, p_g)), 4),
                }
            )
    seg_out = pd.DataFrame(seg_rows)
    seg_out.to_csv("reports/segment_results.csv", index=False)

    print(f"OOT 10% Policy (K={k10}): Label-Conditioned Net=INR {lbl_net_10:,.0f} | Prob Expected Net=INR {exp_net_10:,.0f} | Random=INR {rnd_net_10:,.0f}")
    print("\nTop 5 Raw-Column Joint Permutation Importances (PR-AUC drop):")
    print(perm_df.sort_values("pr_auc_drop_mean", ascending=False).head(5).to_string(index=False))
    print("\n3 Customer Explanations (with separate presence vs text attribution):")
    for e in explanations:
        print("-", e["plain_english_explanation"])


if __name__ == "__main__":
    run_explainability()
