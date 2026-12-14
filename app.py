"""ChurnGuard — Retention Analytics & Call-List Optimization Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.clean import clean_dataframe
from src.evaluate import get_matured_training_mask
from src.optimize import (
    BREAK_EVEN_PROB,
    CALL_COST_INR,
    EXPECTED_RETURN_PER_CHURNER,
    MAX_CALL_BUDGET,
    compute_expected_net_value,
    expected_random_net_value,
    select_production_call_list,
)

HISTORICAL_TRAIN_CHURN_RATE = 2225 / 12000  # 0.1854166... (deduplicated Jan-Aug train)

CHART_BG = "#E8F0FC"
AXIS_COLOR = "#1E3A8A"
GRID_COLOR = "#C7D7F0"

st.set_page_config(
    page_title="ChurnGuard — NetSwift Retention Analytics",
    page_icon="CG",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colorful analytics styling (no stark black or plain white)
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #EDF3FC 0%, #E7F5F2 100%);
        color: #1B2A4A;
    }
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #DCE7F9 0%, #D4EFEA 100%);
        border-right: 2px solid #93C5FD;
    }
    .cg-hero {
        background: linear-gradient(135deg, #1E3A8A 0%, #0F766E 65%, #0D9488 100%);
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.16);
    }
    .cg-hero h1 {
        color: #FEF9C3;
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .cg-hero p {
        color: #CCFBF1;
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #E0ECFF 0%, #DCFCE7 100%);
        border: 1px solid #93C5FD;
        border-left: 5px solid #0D9488;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 2px 6px rgba(15, 118, 110, 0.08);
    }
    div[data-testid="stMetric"]:nth-of-type(2) { border-left-color: #2563EB; }
    div[data-testid="stMetric"]:nth-of-type(3) { border-left-color: #D97706; }
    div[data-testid="stMetric"]:nth-of-type(4) { border-left-color: #7C3AED; }
    div[data-testid="stMetric"]:nth-of-type(5) { border-left-color: #E11D48; }
    div[data-testid="stMetricLabel"] { color: #1E3A8A !important; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #0F172A !important; }
    h2, h3, h4 { color: #1E3A8A !important; }
    .cg-pill {
        display: inline-block;
        background: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #93C5FD;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply cohesive colorful background and navy/slate axis styling to Altair charts."""
    return (
        chart.configure(background=CHART_BG)
        .configure_view(fill=CHART_BG, stroke="#93C5FD", strokeWidth=1)
        .configure_axis(
            labelColor=AXIS_COLOR,
            titleColor=AXIS_COLOR,
            gridColor=GRID_COLOR,
            domainColor="#64748B",
        )
        .configure_legend(labelColor=AXIS_COLOR, titleColor=AXIS_COLOR)
    )


@st.cache_data
def load_dashboard_data() -> dict[str, object]:
    preds = pd.read_csv("predictions.csv")
    meta = json.loads(Path("models/model_metadata.json").read_text(encoding="utf-8"))
    experiments = pd.read_csv("reports/experiments.csv")
    model_results = pd.read_csv("reports/model_results.csv")
    july_sens = pd.read_csv("reports/july_sensitivity.csv")
    segments = pd.read_csv("reports/segment_results.csv")
    audit = pd.read_csv("reports/data_audit.csv")
    explanations = json.loads(Path("reports/customer_explanations.json").read_text(encoding="utf-8"))

    test_path = Path("data/test.csv")
    if test_path.exists():
        test_raw = pd.read_csv(test_path)
        test_clean = clean_dataframe(test_raw, is_train=False)
        merged = test_clean.merge(preds, on="customer_id", how="inner")
        merged["raw_last_ticket_note"] = test_raw["last_ticket_note"].fillna("")
        has_test_features = True
    else:
        merged = preds.copy()
        has_test_features = False

    return {
        "preds": preds,
        "merged": merged,
        "has_test_features": has_test_features,
        "meta": meta,
        "experiments": experiments,
        "model_results": model_results,
        "july_sens": july_sens,
        "segments": segments,
        "audit": audit,
        "explanations": explanations,
    }


@st.cache_resource
def load_model_and_ref_mean() -> tuple[object | None, np.ndarray | None, list[str]]:
    model_path = Path("models/best_model.joblib")
    if not model_path.exists():
        return None, None, []
    model = joblib.load(model_path)
    base_pipe = model.base_estimator
    prep = base_pipe.named_steps["prep"]
    feat_names = list(prep.named_steps["preprocess"].get_feature_names_out())

    train_path = Path("data/train.csv")
    if train_path.exists():
        tr_clean = clean_dataframe(pd.read_csv(train_path), is_train=True)
        matured = tr_clean.loc[get_matured_training_mask(tr_clean, "2026-09-01")]
        X_ref = prep.transform(matured)
        mean_ref = np.mean(X_ref, axis=0)
    else:
        mean_ref = None
    return model, mean_ref, feat_names


def _compute_row_attributions(
    model: object,
    mean_ref: np.ndarray | None,
    feat_names: list[str],
    raw_row_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute exact linear log-odds contributions from the saved final model."""
    base_pipe = model.base_estimator
    prep = base_pipe.named_steps["prep"]
    clf = base_pipe.named_steps["clf"]
    X_row = prep.transform(raw_row_df)[0]
    coefs = clf.coef_[0]
    contribs = (X_row - mean_ref) * coefs if mean_ref is not None else X_row * coefs

    row_s = raw_row_df.iloc[0]
    has_note = float(row_s.get("has_ticket_note", 0.0)) == 1.0
    grouped: dict[str, float] = {}
    for j, fname in enumerate(feat_names):
        val_c = float(contribs[j])
        if fname.startswith("text__"):
            if not has_note:
                continue
            note_txt = str(row_s.get("last_ticket_note", ""))
            key = f"last_ticket_note text ('{note_txt}')"
            grouped[key] = grouped.get(key, 0.0) + val_c
        elif fname == "num__has_ticket_note":
            key = f"has_ticket_note = {int(row_s.get('has_ticket_note', 0))} (note presence)"
            grouped[key] = grouped.get(key, 0.0) + val_c
        elif fname.startswith("num__missingindicator_"):
            col = fname.replace("num__missingindicator_", "")
            key = f"Missing {col}"
            grouped[key] = grouped.get(key, 0.0) + val_c
        elif fname.startswith("num__"):
            col = fname.replace("num__", "")
            val = row_s.get(col, "")
            key = f"{col} = {val}" if pd.notna(val) and val != "" else col
            grouped[key] = grouped.get(key, 0.0) + val_c
        elif fname.startswith("cat__"):
            rest = fname.replace("cat__", "")
            label = rest
            for prefix in ("contract_type_", "plan_type_", "payment_method_", "city_"):
                if rest.startswith(prefix):
                    col = prefix[:-1]
                    label = f"{col} = {row_s.get(col, rest[len(prefix):])}"
                    break
            grouped[label] = grouped.get(label, 0.0) + val_c

    df_attr = pd.DataFrame(
        [{"feature": k, "log_odds_contribution": round(v, 4)} for k, v in grouped.items()]
    )
    df_attr["abs_val"] = df_attr["log_odds_contribution"].abs()
    return df_attr.sort_values("abs_val", ascending=False).drop(columns=["abs_val"]).head(10)


def _suggest_action(row: pd.Series) -> str:
    note = str(row.get("last_ticket_note", "")).lower()
    if "moving" in note:
        return "Offer zero-fee relocation transfer or temporary pause option within service footprint."
    if "speed" in note or "disconnect" in note or float(row.get("outage_hours_90d", 0) or 0) >= 6:
        return "Lead with proactive line/router diagnostics and a service-reliability credit."
    if "competitor" in note or "billing" in note or str(row.get("contract_type", "")) == "month-to-month":
        return "Offer targeted multi-month loyalty discount and annual-plan price lock."
    return "Offer personalized retention discount and autopay/plan-fit review."


def render_overview(data: dict[str, object]) -> None:
    preds: pd.DataFrame = data["preds"]  # type: ignore[assignment]
    merged: pd.DataFrame = data["merged"]  # type: ignore[assignment]
    meta: dict[str, object] = data["meta"]  # type: ignore[assignment]

    probs = preds["churn_probability"].to_numpy(dtype=float)
    contacts = preds["contact"].to_numpy(dtype=int)
    n_calls = int(contacts.sum())
    exp_net = compute_expected_net_value(probs, contacts)
    cutoff_p = float(preds.loc[preds["contact"] == 1, "churn_probability"].min()) if n_calls > 0 else 0.0

    st.subheader("Overview — September–October 2026 Retention Plan")
    st.caption(
        "All test financial figures are **model-based expected net value estimates** "
        "(`3200 × p − 300` per call, assuming 40% save rate and ₹8,000 retained value). "
        "Hidden test labels are unavailable."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Customers", f"{len(preds):,}")
    c2.metric("Call Budget / Selected", f"{n_calls} / {MAX_CALL_BUDGET}")
    c3.metric("Mean Churn Risk", f"{probs.mean():.2%}")
    c4.metric("Call-List Cutoff p", f"{cutoff_p:.3f}")
    c5.metric("Est. Expected Net Value", f"₹{exp_net:,.0f}")

    st.markdown("---")
    left, right = st.columns([1.35, 1.0])

    with left:
        st.markdown("#### Predicted Churn Risk Distribution")
        hist_df = pd.DataFrame(
            {
                "churn_probability": probs,
                "Decision": np.where(contacts == 1, "Contact (Top 400)", "Skip"),
            }
        )
        hist = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.90)
            .encode(
                x=alt.X("churn_probability:Q", bin=alt.Bin(maxbins=35), title="Predicted 60-Day Churn Probability"),
                y=alt.Y("count():Q", title="Customers"),
                color=alt.Color(
                    "Decision:N",
                    scale=alt.Scale(domain=["Contact (Top 400)", "Skip"], range=["#E11D48", "#2563EB"]),
                ),
                tooltip=["Decision:N", "count():Q"],
            )
            .properties(height=320)
        )
        rules_df = pd.DataFrame(
            [
                {"x": BREAK_EVEN_PROB, "Threshold": "Break-even (0.094)", "col": "#D97706"},
                {"x": cutoff_p, "Threshold": f"400-call cutoff ({cutoff_p:.3f})", "col": "#7C3AED"},
            ]
        )
        rules = alt.Chart(rules_df).mark_rule(strokeDash=[5, 4], size=2.5).encode(
            x="x:Q",
            color=alt.Color("col:N", scale=None),
        )
        st.altair_chart(_style_chart(hist + rules), width="stretch")

    with right:
        st.markdown("#### Active Production Model Summary")
        st.markdown(
            f"""
            <span class="cg-pill">Model: {meta['selected_experiment_id']}</span>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            - **Model Family:** `{meta['model_family']}` (`calibration = {meta['calibration_method']}`)
            - **Final Training Window:** `2026-01-01` to `2026-07-01` (**{meta['final_train_rows']:,}** matured rows)
            - **Jul–Aug OOT ROC-AUC / PR-AUC:** `{meta['oot_metrics']['roc_auc']:.4f}` / `{meta['oot_metrics']['pr_auc']:.4f}`
            - **Jul–Aug OOT Prec@308 / Brier:** `{meta['oot_metrics']['precision_at_10pct']:.4f}` / `{meta['oot_metrics']['brier_score']:.4f}`
            - **Eligible Above Break-Even (`p > 0.09375`):** `{(probs > BREAK_EVEN_PROB).sum():,}` / `{len(probs):,}`
            """
        )

    if data["has_test_features"]:
        st.markdown("#### Test Segment Breakdown (Feature Distributions & Model Call Share)")
        s1, s2 = st.columns(2)
        with s1:
            by_plan = (
                merged.groupby("plan_type", as_index=False)
                .agg(customers=("customer_id", "count"), mean_prob=("churn_probability", "mean"), calls=("contact", "sum"))
                .sort_values("mean_prob", ascending=False)
            )
            by_plan["mean_prob"] = by_plan["mean_prob"].round(4)
            plan_chart = (
                alt.Chart(by_plan)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("plan_type:N", sort="-y", title="Plan Type"),
                    y=alt.Y("mean_prob:Q", title="Mean Predicted Churn Risk"),
                    color=alt.Color(
                        "plan_type:N",
                        scale=alt.Scale(
                            domain=["Business", "Premium", "Standard", "Basic"],
                            range=["#E11D48", "#7C3AED", "#0D9488", "#2563EB"],
                        ),
                        legend=None,
                    ),
                    tooltip=["plan_type:N", "customers:Q", "mean_prob:Q", "calls:Q"],
                )
                .properties(height=230)
            )
            st.altair_chart(_style_chart(plan_chart), width="stretch")
            st.dataframe(by_plan, width="stretch", hide_index=True)
        with s2:
            by_month = (
                merged.groupby("snapshot_month", as_index=False)
                .agg(customers=("customer_id", "count"), mean_prob=("churn_probability", "mean"), calls=("contact", "sum"))
            )
            by_month["mean_prob"] = by_month["mean_prob"].round(4)
            by_contract = (
                merged.groupby("contract_type", as_index=False)
                .agg(customers=("customer_id", "count"), mean_prob=("churn_probability", "mean"), calls=("contact", "sum"))
                .sort_values("mean_prob", ascending=False)
            )
            by_contract["mean_prob"] = by_contract["mean_prob"].round(4)
            contract_chart = (
                alt.Chart(by_contract)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("contract_type:N", sort="-y", title="Contract Type"),
                    y=alt.Y("mean_prob:Q", title="Mean Predicted Churn Risk"),
                    color=alt.Color(
                        "contract_type:N",
                        scale=alt.Scale(domain=["month-to-month", "annual"], range=["#D97706", "#059669"]),
                        legend=None,
                    ),
                    tooltip=["contract_type:N", "customers:Q", "mean_prob:Q", "calls:Q"],
                )
                .properties(height=230)
            )
            st.altair_chart(_style_chart(contract_chart), width="stretch")
            st.dataframe(by_month, width="stretch", hide_index=True)


def render_model_analytics(data: dict[str, object]) -> None:
    st.subheader("Model Analytics — Retrospective Jul–Aug OOT Selection & Ablations")
    st.info(
        "Evaluation protocol: All models below were trained on matured **Jan–May 2026** rows (`n=7,487`), "
        "excluding **June 2026** (`1,436` rows) for 60-day label maturation, and evaluated on **Jul–Aug 2026** "
        "(`n=3,077`, equal-proportion 10% call cap `K=308`). Because August 1 outcomes mature on Sep 30, "
        "Jul–Aug is a retrospective offline selection set rather than a pristine lookahead-free Sep 1 simulation."
    )

    exp_df: pd.DataFrame = data["experiments"]  # type: ignore[assignment]
    july_df: pd.DataFrame = data["july_sens"]  # type: ignore[assignment]
    seg_df: pd.DataFrame = data["segments"]  # type: ignore[assignment]

    st.markdown("#### 1. Controlled 3-Way Support-Ticket Ablation (Logistic Regression, No Raw Charge)")
    ablation_ids = [
        "exp_ablation_A_note_free",
        "exp_ablation_B_note_presence_only",
        "exp_06_logreg_notes_shift_robust",
    ]
    abl_view = exp_df[exp_df["experiment_id"].isin(ablation_ids)].sort_values("pr_auc")[
        [
            "experiment_id",
            "include_note_presence",
            "include_text",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "precision_at_10pct",
            "recall_at_10pct",
            "label_net_10pct_inr",
        ]
    ]
    abl_bar = (
        alt.Chart(abl_view)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            x=alt.X("pr_auc:Q", title="Jul–Aug OOT PR-AUC (Average Precision)", scale=alt.Scale(domain=[0, 0.7])),
            y=alt.Y("experiment_id:N", sort=abl_view["experiment_id"].tolist(), title="Ablation Stage"),
            color=alt.Color(
                "experiment_id:N",
                scale=alt.Scale(
                    domain=abl_view["experiment_id"].tolist(),
                    range=["#D97706", "#2563EB", "#0D9488"],
                ),
                legend=None,
            ),
            tooltip=["experiment_id:N", "roc_auc:Q", "pr_auc:Q", "precision_at_10pct:Q", "label_net_10pct_inr:Q"],
        )
        .properties(height=165)
    )
    st.altair_chart(_style_chart(abl_bar), width="stretch")
    st.dataframe(abl_view, width="stretch", hide_index=True)
    st.caption(
        "As-of assumption: Ticket timestamps are absent in the dataset; keeping `exp_06` follows the brief's "
        "snapshot schema (32.55% test note presence). If pre-scoring ticket timing cannot be guaranteed in production, "
        "`exp_ablation_A_note_free` is the safe fallback."
    )

    st.markdown("#### 2. Full Model & Charge-Shift Benchmark (Baseline vs LightGBM vs XGBoost vs Final)")
    bench_cols = [
        "experiment_id",
        "model_family",
        "include_note_presence",
        "include_text",
        "include_raw_charge",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "precision_at_10pct",
        "label_net_10pct_inr",
        "oot_mean_pred_p",
        "test_mean_pred_p",
    ]
    st.dataframe(exp_df[bench_cols], width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 3. Calibration Reliability (Apr–May OOF)")
        if Path("reports/figures/07_calibration_reliability.png").exists():
            st.image("reports/figures/07_calibration_reliability.png", width="stretch")
    with c2:
        st.markdown("#### 4. Global Drivers (Joint Permutation & Coefficients)")
        if Path("reports/figures/09_global_drivers.png").exists():
            st.image("reports/figures/09_global_drivers.png", width="stretch")

    st.markdown("#### 5. July-Only Selection Sensitivity & Retrospective August Check")
    st.dataframe(july_df, width="stretch", hide_index=True)

    st.markdown("#### 6. Descriptive City & Age Segment Check (Jul–Aug OOT)")
    st.dataframe(seg_df, width="stretch", hide_index=True)


def render_customer_intelligence(data: dict[str, object]) -> None:
    st.subheader("Customer Intelligence — Prioritized Retention Call List & Explanations")
    merged: pd.DataFrame = data["merged"]  # type: ignore[assignment]
    explanations: list[dict[str, object]] = data["explanations"]  # type: ignore[assignment]
    model, mean_ref, feat_names = load_model_and_ref_mean()

    if not data["has_test_features"]:
        st.warning("`data/test.csv` is not present locally; displaying precomputed call-list explanations and prediction rows.")
        st.dataframe(merged.sort_values("churn_probability", ascending=False).head(400), width="stretch", hide_index=True)
        for ex in explanations:
            with st.expander(f"{ex['customer_id']} — Risk {ex['churn_probability']:.1%} | Est. Net ₹{ex['expected_net_value_inr']:,.0f}"):
                st.write(ex["plain_english_explanation"])
                st.dataframe(pd.DataFrame(ex["top_risk_attributions"]), width="stretch", hide_index=True)
        return

    f1, f2, f3, f4 = st.columns(4)
    only_called = f1.checkbox("Show final call list only (contact = 1)", value=True)
    cities = ["All"] + sorted(merged["city"].unique().tolist())
    sel_city = f2.selectbox("City", cities)
    plans = ["All"] + sorted(merged["plan_type"].unique().tolist())
    sel_plan = f3.selectbox("Plan Type", plans)
    search_id = f4.text_input("Search customer_id", value="").strip().upper()

    view = merged.copy()
    if only_called:
        view = view[view["contact"] == 1]
    if sel_city != "All":
        view = view[view["city"] == sel_city]
    if sel_plan != "All":
        view = view[view["plan_type"] == sel_plan]
    if search_id:
        view = view[view["customer_id"].str.contains(search_id, case=False, na=False)]

    view = view.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    display_cols = [
        "customer_id",
        "snapshot_month",
        "city",
        "plan_type",
        "contract_type",
        "tenure_months",
        "outage_hours_90d",
        "support_tickets_90d",
        "late_payments_12m",
        "raw_last_ticket_note",
        "churn_probability",
        "contact",
    ]
    st.write(f"Showing **{len(view):,}** matching customers.")
    st.dataframe(view[display_cols], width="stretch", height=320, hide_index=True)

    st.markdown("#### Individual Customer Attribution Inspector (Live Saved Model)")
    if len(view) > 0 and model is not None:
        default_ids = [ex["customer_id"] for ex in explanations if ex["customer_id"] in set(view["customer_id"])]
        options = view["customer_id"].tolist()[:250]
        for did in reversed(default_ids):
            if did in options:
                options.remove(did)
                options.insert(0, did)
        chosen_cid = st.selectbox("Select customer to inspect", options)
        row_df = view[view["customer_id"] == chosen_cid].head(1)
        row_s = row_df.iloc[0]

        prob = float(row_s["churn_probability"])
        exp_val = EXPECTED_RETURN_PER_CHURNER * prob - CALL_COST_INR
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Customer", str(chosen_cid))
        m2.metric("Predicted Risk", f"{prob:.2%}")
        m3.metric("Model-Est. Net Value", f"₹{exp_val:,.0f}")
        m4.metric("Final Call Decision", "CALL (1)" if int(row_s["contact"]) == 1 else "SKIP (0)")

        st.markdown(f"**Suggested heuristic outreach (not causal proof):** {_suggest_action(row_s)}")
        attr_df = _compute_row_attributions(model, mean_ref, feat_names, row_df)
        chart = (
            alt.Chart(attr_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("log_odds_contribution:Q", title="Centered Log-Odds Attribution (+ increases risk)"),
                y=alt.Y("feature:N", sort="-x", title="Feature / Observed Value"),
                color=alt.condition(
                    alt.datum.log_odds_contribution > 0,
                    alt.value("#E11D48"),
                    alt.value("#059669"),
                ),
                tooltip=["feature:N", "log_odds_contribution:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(_style_chart(chart), width="stretch")


def render_retention_optimizer(data: dict[str, object]) -> None:
    st.subheader("Retention Optimizer — Interactive Global Budget Simulation (0–400)")
    preds: pd.DataFrame = data["preds"]  # type: ignore[assignment]
    merged: pd.DataFrame = data["merged"]  # type: ignore[assignment]
    probs = preds["churn_probability"].to_numpy(dtype=float)

    budget = st.slider(
        "Global Call Budget (hard-capped at 400 calls)",
        min_value=0,
        max_value=MAX_CALL_BUDGET,
        value=MAX_CALL_BUDGET,
        step=10,
    )

    sim_contact = select_production_call_list(probs, requested_max_calls=budget)
    n_selected = int(sim_contact.sum())
    exp_net = compute_expected_net_value(probs, sim_contact)
    rnd_net = expected_random_net_value(HISTORICAL_TRAIN_CHURN_RATE, n_selected)
    lift = exp_net - rnd_net
    cutoff_p = float(probs[sim_contact == 1].min()) if n_selected > 0 else 1.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Calls", f"{n_selected}")
    k2.metric("Cutoff Probability", f"{cutoff_p:.3f}" if n_selected > 0 else "N/A")
    k3.metric("Model-Est. Expected Net", f"₹{exp_net:,.0f}")
    k4.metric("Est. Lift vs Random*", f"₹{lift:+,.0f}")

    st.caption(
        f"*Random comparison assumes the historical deduplicated training churn prevalence of "
        f"{HISTORICAL_TRAIN_CHURN_RATE:.2%} (`{n_selected} × (0.1854 × ₹3,200 − ₹300)`). "
        "Actual Sep–Oct test churn prevalence and retention profit are unobserved."
    )

    ks = list(range(0, MAX_CALL_BUDGET + 1, 20))
    curve_rows = []
    for k in ks:
        ck = select_production_call_list(probs, requested_max_calls=k)
        nk = int(ck.sum())
        curve_rows.append(
            {
                "calls": k,
                "Strategy": "ChurnGuard Optimizer (Model-Est.)",
                "net_inr": compute_expected_net_value(probs, ck),
            }
        )
        curve_rows.append(
            {
                "calls": k,
                "Strategy": "Random Calling (18.54% Hist. Assumption)",
                "net_inr": expected_random_net_value(HISTORICAL_TRAIN_CHURN_RATE, nk),
            }
        )
    curve_df = pd.DataFrame(curve_rows)
    line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=3.0)
        .encode(
            x=alt.X("calls:Q", title="Global Call Budget (K <= 400)"),
            y=alt.Y("net_inr:Q", title="Estimated Expected Net Value (INR)"),
            color=alt.Color(
                "Strategy:N",
                scale=alt.Scale(
                    domain=["ChurnGuard Optimizer (Model-Est.)", "Random Calling (18.54% Hist. Assumption)"],
                    range=["#0D9488", "#D97706"],
                ),
            ),
            tooltip=["calls:Q", "Strategy:N", "net_inr:Q"],
        )
        .properties(height=320)
    )
    sel_pt = alt.Chart(pd.DataFrame([{"calls": n_selected, "net_inr": exp_net}])).mark_point(
        size=130, color="#E11D48", filled=True
    ).encode(x="calls:Q", y="net_inr:Q")
    st.altair_chart(_style_chart(line + sel_pt), width="stretch")

    export_df = merged.copy()
    export_df["selected_at_budget"] = sim_contact
    selected_export = (
        export_df[export_df["selected_at_budget"] == 1]
        .sort_values("churn_probability", ascending=False)
        .drop(columns=["selected_at_budget"])
    )
    st.download_button(
        label=f"Download Selected Ad-Hoc Call List ({len(selected_export)} rows, CSV)",
        data=selected_export.to_csv(index=False).encode("utf-8"),
        file_name=f"churnguard_adhoc_call_list_top_{n_selected}.csv",
        mime="text/csv",
        help="Ad-hoc filtered call list for retention outreach; the official 4,000-row submission file remains predictions.csv.",
    )


def main() -> None:
    st.markdown(
        """
        <div class="cg-hero">
            <h1>ChurnGuard — NetSwift Retention Analytics</h1>
            <p>HSR Hi-Tech Solutions ML Intern Assignment · Shift-Robust Logistic Regression + TF-IDF · 60-Day Label Maturation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data = load_dashboard_data()
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Model Analytics",
            "Customer Intelligence",
            "Retention Optimizer",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Economics Rule**\n"
        "- Call cost: ₹300\n"
        "- Save rate: 40% (₹3,200 gross)\n"
        "- Break-even: `p > 9.375%`\n"
        "- Global budget: `<= 400` calls"
    )

    if page == "Overview":
        render_overview(data)
    elif page == "Model Analytics":
        render_model_analytics(data)
    elif page == "Customer Intelligence":
        render_customer_intelligence(data)
    else:
        render_retention_optimizer(data)


if __name__ == "__main__":
    main()
