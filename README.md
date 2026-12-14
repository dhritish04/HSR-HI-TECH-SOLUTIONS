# ChurnGuard — Broadband Customer Churn Prediction & Retention Optimization

End-to-end machine learning pipeline for **NetSwift Broadband** (HSR Hi-Tech Solutions ML Intern Assignment) to predict 60-day customer churn (`churned_next_60d`) and select a profit-maximizing retention call list (`<= 400` calls across September–October 2026).

---

## 1. Business Problem & Retention Economics

NetSwift Broadband takes monthly snapshots of active customers and tracks whether each customer cancels within the next 60 days. For the two-month test horizon (`2026-09-01` and `2026-10-01`, `4,000` customers), the retention team has a single global budget of **at most 400 calls**.

| Business Parameter | Value |
|---|---:|
| Cost per retention call + discount offer | ₹300 |
| Retention success rate (for true would-be churners) | 40% |
| Value of retaining one customer (~12 months margin) | ₹8,000 |
| Expected gross return per true churner called | `0.40 × ₹8,000 = ₹3,200` |
| Expected net value for predicted churn probability `p` | `3200 * p - 300` |
| Break-even churn probability (`3200 * p - 300 > 0`) | `300 / 3200 = 0.09375` (**9.375%**) |

Customers are ranked by exported `churn_probability` descending (with a deterministic stable tie-breaker preserving original input order), filtered to strictly positive expected net value (`p > 0.09375`), and truncated at a hard global cap of **400** calls.

---

## 2. Repository Structure & Setup

```text
├── data/                         # NOT committed; place train.csv and test.csv here
├── notebooks/
│   └── 01_eda.ipynb              # Exploratory analysis & 6 segment/audit charts
├── src/
│   ├── __init__.py
│   ├── audit.py                  # Programmatic data audit & snapshot verification
│   ├── clean.py                  # Stateless cleaning, schema checks, leakage removal
│   ├── features.py               # Reusable sklearn Pipeline with independent feature flags
│   ├── evaluate.py               # 60-day maturation enforcement & ranking/value metrics
│   ├── optimize.py               # Call-list optimizer + hard 400-call production cap
│   ├── calibrate.py              # Earlier-OOF Platt & Isotonic calibration checks
│   ├── train.py                  # OOT selection, 3-way ablations, July sensitivity, model save
│   └── explain.py                # Joint permutation importance, value curve, 3 explanations, segments
├── models/
│   ├── best_model.joblib         # Saved production pipeline (0.0045 MB)
│   └── model_metadata.json       # Training cutoff, feature flags, OOT metrics
├── reports/
│   ├── figures/                  # EDA, calibration, net-value, and driver plots
│   ├── data_audit.csv
│   ├── experiments.csv
│   ├── model_results.csv
│   ├── july_sensitivity.csv
│   ├── segment_results.csv
│   └── customer_explanations.json
├── tests/
│   ├── test_cleaning.py
│   └── test_optimizer.py
├── predict.py                    # Fresh-process CLI scoring script (hard-capped at 400)
├── app.py                        # Interactive Streamlit analytics & optimizer dashboard
├── final_prompt.md               # Record of final implementation & review prompts
├── predictions.csv               # 4,000 test predictions (customer_id,churn_probability,contact)
├── requirements.txt              # Pinned Python 3.12 dependencies
├── .gitattributes
├── .gitignore
└── README.md
```

### Environment Setup & Exact Run Commands

1. Place `train.csv` and `test.csv` inside `data/` (excluded from Git via `.gitignore`).
2. Install pinned dependencies (Python 3.10+, tested on Python `3.12.10`):

```bash
pip install -r requirements.txt
```

3. Run the audit, training/calibration, inference, explainability, tests, and notebook execution from the repository root:

```bash
python -m src.audit
python -m src.train
python predict.py --input data/test.csv --output predictions.csv
python -m src.explain
python -m pytest -v
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
streamlit run app.py
```

*Note on `predict.py` call budget:* `select_production_call_list` enforces `min(400, max(int(max_calls), 0), len(probs))`, so final inference can never emit more than 400 contacts even if a larger `--max-calls` is requested, and gracefully caps at `len(probs)` on smaller conforming CSVs.

---

## 3. Data Audit & Cleaning

All snapshot dates in `train.csv` (`2026-01-01`–`2026-08-01`) and `test.csv` (`2026-09-01`–`2026-10-01`) were programmatically verified to be valid first-of-month dates (`0` invalid dates). Full counts are in [reports/data_audit.csv](reports/data_audit.csv).

| Issue / Finding | Raw Train (12,180) | Dedup Train (12,000) | Test (4,000) | Action & Justification |
|---|---:|---:|---:|---|
| Exact duplicate rows | 180 | 0 | 0 | **Dropped in training only** (`is_train=True`); never drop rows at inference so all 4,000 test rows stay aligned. |
| Duplicate `(customer_id, snapshot_month)` | 180 | 0 | 0 | Resolved by deduplication; all remaining `(id, month)` pairs are unique. |
| **Leakage:** `final_bill_amount` non-null | 2,255 | 2,225 | 0 | **Excluded unconditionally** — non-null for 100% of training churners, 0% of non-churners, and 0 rows in test. |
| **Leakage:** `retention_offer_sent == 1` | 2,279 | 2,248 | 0 | **Excluded unconditionally** — logged when a customer contacts NetSwift asking to cancel (86.7% churn in train vs 0 rows in test). |
| Missing `city` | 354 | 349 | 127 | Mapped to `"Unknown"` before one-hot encoding. |
| Non-canonical `city` casing | 1,610 | 1,585 | 561 | Stripped whitespace and Title-cased (`21` raw casing variants collapse to `7` cities). |
| Non-`Y`/`N` `autopay` encodings (`yes`/`no`, `1`/`0`) | 3,091 | 3,036 | 1,050 | Standardized deterministically to binary `1.0` / `0.0`. |
| Missing `age` (`NaN`) | 744 | 724 | 226 | Imputed with training-split median + missingness indicator inside `ColumnTransformer`. |
| Invalid sentinel `age` (`0` or `999`; `<18` or `>100`) | 135 | 131 | 41 | Replaced with `NaN` (documented assumption: adult ages span 18–69) before median imputation. |
| Negative `tenure_months` | 136 | 133 | 34 | Repaired from `snapshot_month - signup_date` calendar months (`abs(tenure)` matches calendar diff in ~97% of negative rows). |
| Missing `avg_speed_mbps` | 482 | 473 | 131 | Imputed with training median + missingness indicator. |
| Missing `data_usage_gb` | 243 | 236 | 77 | Imputed with training median + missingness indicator. |
| Missing `last_ticket_note` | 8,357 | 8,240 | 2,698 | Filled with `""` + `has_ticket_note` indicator; non-empty in **32.55%** of test rows (`31.33%` dedup train), isolated via 3-way ablation. |
| Overlapping `customer_id` (train vs test) | 50 | 50 | 50 | `0/50` share `signup_date` (ID collisions); `customer_id` excluded from all features, retained only for output alignment. |

---

## 4. Exploratory Analysis (6 Charts + Takeaways)

1. **Target & Monthly Trend** ([01_target_and_monthly_trend.png](reports/figures/01_target_and_monthly_trend.png)): Overall deduplicated churn is **18.54%** (2,225/12,000), holding steady between 16.0% and 19.9% across Jan–Aug 2026.
2. **Leakage Evidence** ([02_leakage_evidence.png](reports/figures/02_leakage_evidence.png)): Left panel shows observed train churn rates (`final_bill_amount` present: 100.0%; `retention_offer_sent=1`: 86.7%), while right panel contrasts signal availability (`18.5%`–`18.7%` in train vs `0.0%` in unlabelled test).
3. **Contract, Plan & Autopay** ([03_churn_by_contract_plan_autopay.png](reports/figures/03_churn_by_contract_plan_autopay.png)): Month-to-month contracts (25.0%), Business plans (28.8%), and non-autopay accounts (21.8%) churn at 1.5x–2.4x the rate of annual (10.5%) or autopay (14.5%) customers.
4. **Service Friction** ([04_churn_by_service_friction.png](reports/figures/04_churn_by_service_friction.png)): Churn rises steeply with >10h outages (37.4%), 4+ support tickets (39.0%), slowest-quartile speeds (23.0%), and 3+ late payments (30.2%).
5. **Support Ticket Notes** ([05_churn_by_ticket_note.png](reports/figures/05_churn_by_ticket_note.png)): Six complaint/cancel-intent ticket notes carry 60.8%–70.7% churn vs 11.1%–15.9% for routine or missing notes, and 32.55% of test snapshots contain notes.
6. **Monthly Charge Shift** ([06_monthly_charge_shift.png](reports/figures/06_monthly_charge_shift.png)): Sep–Oct 2026 (`test.csv`) reflects an ~8% price increase across every plan tier (mean ₹945.58 → ₹1,027.61), while within-plan correlation between `monthly_charge` and churn is near zero (`-0.008` to `+0.058`).

---

## 5. Temporal Validation Design & Deployment Realism

Because `churned_next_60d` records cancellations over the 60 days following `snapshot_month`, a training label is eligible at scoring date $t_{\text{score}}$ only when `snapshot_date + 60 days <= scoring_date`.

| Role | Snapshots | Rows (Dedup) | Maturation Status |
|---|---|---:|---|
| **OOT Training** | Jan–May 2026 | 7,487 | Matured by `2026-07-01` (`2026-05-01 + 60d = 2026-06-30 <= 2026-07-01`) |
| **Maturation Gap** | June 2026 | 1,436 | Excluded (`2026-06-01 + 60d = 2026-07-31 > 2026-07-01`) |
| **Retrospective OOT Model-Selection Set** | Jul–Aug 2026 | 3,077 | Used to compare models, ablations & calibrators (`542` churners, `17.61%`) |
| **Earlier OOF Calibration Folds** | Apr–May 2026 | 3,024 | Fitted strictly on earlier matured rows (`Jan` → `Apr`; `Jan–Mar` → `May`), separated from Jul–Aug |
| **Final Production Fit** | Jan–Jul 2026 | 10,456 | Matured by `2026-09-01` (`2026-07-01 + 60d = 2026-08-30 <= 2026-09-01`; Aug excluded) |
| **Unlabelled Test** | Sep–Oct 2026 | 4,000 | Scored via `predict.py` |

**Important temporal qualification:** Although the final model fit uses only snapshots whose outcomes matured by `2026-09-01` (`Jan–Jul`, `10,456` rows), model/feature/calibration selection used the **Jul–Aug 2026** selection set—and `August 1` outcomes mature on `September 30`. Therefore, this workflow is a **retrospective offline assignment model-selection experiment**, not a pristine lookahead-free historical September 1 simulation, and Jul–Aug should not be interpreted as an untouched final test set.

### July-Only Selection Sensitivity Analysis ([reports/july_sensitivity.csv](reports/july_sensitivity.csv))
To check whether model ranking holds using only July outcomes (`n=1,533`, matured `2026-08-30 <= 2026-09-01`), we evaluated the core candidates on **July-only** (`K=153` at 10%) and checked **August** (`n=1,544`, `K=154`) retrospectively (noting August was already inspected during development):

| Experiment | Jul ROC | Jul PR-AUC | Jul Prec@153 | Aug ROC | Aug PR-AUC | Aug Prec@154 |
|---|---:|---:|---:|---:|---:|---:|
| **`exp_06_logreg_notes_shift_robust`** | **0.8365** | **0.5906** | **0.6667** | **0.8263** | **0.5844** | 0.7013 |
| `exp_09_xgb_notes_shift_robust` | 0.8312 | 0.5744 | 0.6340 | 0.8177 | 0.5572 | **0.7078** |
| `exp_08_lgbm_notes_shift_robust` | 0.8309 | 0.5722 | 0.6340 | 0.8166 | 0.5545 | 0.6818 |
| `exp_ablation_B_note_presence_only` | 0.8015 | 0.4774 | 0.5752 | 0.7905 | 0.5015 | 0.6169 |
| `exp_ablation_A_note_free` | 0.7617 | 0.3980 | 0.4837 | 0.7565 | 0.4224 | 0.5130 |

`exp_06_logreg_notes_shift_robust` ranks #1 on July-only as well as on the combined Jul–Aug selection set.

---

## 6. Model Comparison, Ticket-Note & Charge Ablations

All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `TfidfVectorizer`) is fitted strictly on training folds. Metrics below are measured on the **Jul–Aug 2026 Retrospective OOT Model-Selection Set** (`n=3,077`, equal-proportion 10% call cap `K=308`; PR-AUC is Average Precision). Full log in [reports/experiments.csv](reports/experiments.csv).

### A. Controlled 3-Way Support-Ticket Ablation (Logistic Regression, `C=0.5`, No Raw Charge)

| Configuration | `has_ticket_note` | TF-IDF Text | ROC-AUC | PR-AUC | Brier | Prec@308 | Label-Conditioned Net (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A (`exp_ablation_A_note_free`)** — Completely note-free | No | No | 0.7590 | 0.4080 | 0.1253 | 0.5097 | 410,000 |
| **B (`exp_ablation_B_note_presence_only`)** — Presence only | Yes | No | 0.7955 | 0.4885 | 0.1173 | 0.5942 | 493,200 |
| **C (`exp_06_logreg_notes_shift_robust`)** — Full ticket features | Yes | Yes | **0.8308** | **0.5850** | **0.1045** | **0.6753** | **573,200** |

**As-of availability assumption:** The brief defines `last_ticket_note` as the free-text summary of the most recent support ticket, and `32.55%` of `test.csv` rows carry non-empty notes (vs `31.33%` in dedup train). However, individual ticket timestamps are not present in the dataset, so presence in `test.csv` alone does not independently prove every note occurred before the snapshot scoring timestamp. Treating `last_ticket_note` as available at snapshot time per the brief supports retaining Configuration C (`exp_06`), while **Configuration A (`exp_ablation_A_note_free`, PR-AUC `0.4080`, Label-Conditioned Net `₹410,000`) is the safe fallback** if pre-scoring ticket timestamps cannot be guaranteed in production.

### B. Baseline vs Stronger Models & Raw-Charge Shift Ablation (`K=308`)

| Experiment | Model Family | Ticket Features | Raw Charge | ROC-AUC | PR-AUC | Brier | Prec@308 | Rec@308 | Label-Cond. Net (₹) | Test Mean `p` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_01_baseline_logreg` | LogisticRegression (basic) | None | Yes | 0.7593 | 0.4077 | 0.1252 | 0.5065 | 0.2878 | 406,800 | 0.1827 |
| `exp_03_lgbm_note_free` | LightGBM (eng.) | None | No | 0.7460 | 0.3777 | 0.1285 | 0.4643 | 0.2638 | 365,200 | 0.1798 |
| `exp_04_xgb_note_free` | XGBoost (eng.) | None | No | 0.7487 | 0.3821 | 0.1278 | 0.4805 | 0.2731 | 381,200 | 0.1802 |
| `exp_07_lgbm_with_notes` | LightGBM | Full | Yes | 0.8248 | 0.5624 | 0.1069 | 0.6558 | 0.3727 | 554,000 | 0.1876 |
| `exp_08_lgbm_notes_shift_robust` | LightGBM | Full | No | 0.8230 | 0.5586 | 0.1072 | 0.6656 | 0.3782 | 563,600 | 0.1848 |
| `exp_09_xgb_notes_shift_robust` | XGBoost | Full | No | 0.8237 | 0.5618 | 0.1067 | 0.6753 | 0.3838 | 573,200 | 0.1851 |
| `exp_05_logreg_with_notes` | LogisticRegression | Full | Yes | **0.8310** | **0.5856** | **0.1045** | 0.6688 | 0.3801 | 566,800 | 0.1891 |
| **`exp_06_logreg_notes_shift_robust`** | **LogisticRegression** | **Full** | **No** | **0.8308** | **0.5850** | **0.1045** | **0.6753** | **0.3838** | **573,200** | **0.1859** |

- **Why plain accuracy is misleading:** Predicting "never churn" scores **81.46%** accuracy on dedup train (`82.39%` on Jul–Aug OOT) while capturing `₹0`. With asymmetric costs (`₹300` cost vs `₹3,200` return), top-decile ranking (`PR-AUC`, `Precision@K`) and probability accuracy (`Brier`) near `0.09375` are what matter.
- **Raw-charge ablation:** Holding full ticket features fixed (`exp_05` vs `exp_06`), removing raw `monthly_charge` and charge-ratio features changed OOT Precision@308 from `0.6688` to `0.6753` (`+₹6,400` label-conditioned net value) and lowered average predicted test probability from `0.1891` to `0.1859` (vs `0.1831` OOT). Because test labels are hidden, actual post-tariff calibration and performance on `test.csv` remain unknown.

### C. Probability Calibration Check ([07_calibration_reliability.png](reports/figures/07_calibration_reliability.png))

Fitted on **3,024 earlier matured OOF rows** (`Apr–May 2026`) and evaluated untouched on Jul–Aug (`K=308`):

| Method | ROC-AUC | PR-AUC | Brier | Prec@308 | Prob-Expected Net (₹) | Label-Cond. Net (₹) |
|---|---:|---:|---:|---:|---:|---:|
| **None (Uncalibrated LogReg) — Retained** | **0.8308** | **0.5850** | **0.1045** | **0.6753** | 630,543 | **573,200** |
| Platt Scaling (OOF) | 0.8308 | 0.5850 | 0.1049 | 0.6753 | 654,042 | 573,200 |
| Isotonic Regression (OOF) | 0.8275 | 0.5582 | 0.1069 | 0.6688 | 680,903 | 566,800 |

---

## 7. Business Decision & Net Value Analysis

- **Equal-Budget Jul–Aug Validation (`3,077` rows, 10% cap `K=308`):**
  - Model selects `308` calls, reaching **208 true churners** (`Precision@308 = 67.53%`, `Recall@308 = 38.38%`).
  - **Label-conditioned expected net value:** `208 × ₹3,200 − 308 × ₹300 =` **₹573,200** (note: this is label-conditioned expected value under the 40% save assumption, not observed monetary profit; probability-based expected net value is **₹630,543**).
  - **Random equal-budget benchmark (`K=308` at 17.61% OOT churn):** **₹81,209** (`+₹491,991` lift, **7.06×** random).
  - *400-call validation sensitivity (13.0% contact rate):* Label-conditioned net value **₹664,000** at `61.25%` precision; values beyond `K=400` on [08_net_value_curve.png](reports/figures/08_net_value_curve.png) are hypothetical sensitivity analysis only.
- **Test Call List ([predictions.csv](predictions.csv), `4,000` rows):**
  - **400 customers** selected (`contact = 1`, `churn_probability` `0.5394` to `0.9823`, median `0.7406`, overall test mean `0.1855`).
  - **Model-estimated expected net value:** **₹826,275** across 400 calls (vs `~₹117,312` for 400 random calls assuming the 18.54% historical dedup churn prevalence; hidden test outcomes are unknown).

---

## 8. Global Drivers, Customer Explanations & Segment Check

### Global Drivers ([09_global_drivers.png](reports/figures/09_global_drivers.png))
Joint raw-column permutation importance (OOT PR-AUC drop using the **Jan–May trained pipeline**, jointly permuting `last_ticket_note` and `has_ticket_note`):
1. `last_ticket_note` (presence + text jointly): **`0.2702`**
2. `contract_type`: **`0.0581`**
3. `late_payments_12m`: **`0.0260`**
4. `support_tickets_90d`: **`0.0254`**
5. `tenure_months`: **`0.0237`**

### 3 Real Selected Customers (Verified in `predictions.csv`, `contact = 1`)
*(Exact centered log-odds attributions from [reports/customer_explanations.json](reports/customer_explanations.json) reporting note presence separately from semantic text; statistical associations, not proven causal effects.)*

1. **`NS480582`** (`2026-09-01`, Delhi, Premium / month-to-month, tenure 20m) — **98.2% risk** (model-estimated expected net **₹2,843**):
   - *Attributions:* `days_since_last_login = 73.0 (+1.99)`, `has_ticket_note = 1 (+1.68)`, `support_tickets_90d = 3 (+0.55)`, `last_ticket_note text ('Billing dispute - charged twice') (+0.54)`, `late_payments_12m = 2 (+0.51)`.
   - *Suggested outreach:* Resolve duplicate-billing dispute with immediate credit and offer multi-month loyalty price lock.
2. **`NS744148`** (`2026-10-01`, Patna, Standard / month-to-month, tenure 33m) — **90.9% risk** (model-estimated expected net **₹2,609**):
   - *Attributions:* `late_payments_12m = 5 (+1.59)`, `support_tickets_90d = 6 (+1.44)`, `outage_hours_90d = 18.5 (+0.82)`, `contract_type = month-to-month (+0.50)`, `days_since_last_login = 16.0 (+0.24)`.
   - *Suggested outreach:* Lead with proactive line/router diagnostics and a service-reliability credit before offering retention terms.
3. **`NS311868`** (`2026-09-01`, Ranchi, Premium / month-to-month, tenure 7m) — **75.7% risk** (model-estimated expected net **₹2,121**):
   - *Attributions:* `has_ticket_note = 1 (+1.68)`, `last_ticket_note text ('Moving to another city next month') (+0.65)`, `contract_type = month-to-month (+0.50)`, `tenure_months = 7.0 (+0.41)`, `autopay = 0.0 (+0.23)`.
   - *Suggested outreach:* Offer a zero-fee relocation transfer or temporary pause option within service coverage.

### Segment Check ([reports/segment_results.csv](reports/segment_results.csv))
Across the 7 named cities (`n=401`–`455` on OOT), ROC-AUC ranged from **0.8124** (Delhi) to **0.8597** (Ranchi), with `"Unknown"` city (`n=89`, 11 churners) at `0.7937` due to small sample size. Across age buckets (`18–29`, `30–44`, `45+`), ROC-AUC stayed uniform (`0.8311`–`0.8329`).

---

## 9. Limitations, Bonus Status & Next Steps

- **Limitations:** Ticket timestamps are unavailable; test labels after the ~8% price hike are unobserved; and the 40% retention uplift / ₹8,000 margin assumptions are uniform across plans.
- **Bonus tasks completed:** 3-way ticket-note ablation, earlier-OOF calibration + reliability plot (`07_calibration_reliability.png`), `10` passing `pytest` unit tests, city/age segment check, CSV experiment log, and interactive Streamlit dashboard (`app.py`, run via `streamlit run app.py`).
- **Bonus tasks not implemented:** FastAPI, Docker.
- **Next steps:** Audit CRM ticket logging timestamps in production and run a randomized holdout A/B test on called high-risk customers to measure true heterogeneous retention uplift.

---

## AI & Resources Used

- **Tools used:** Antigravity IDE / Gemini AI assistant for data-audit scripting, modular `src/` refactoring, matplotlib figure generation, `pytest` boilerplate, Streamlit dashboard, and README drafting (exact prompt specifications recorded in [final_prompt.md](final_prompt.md)); scikit-learn, LightGBM, XGBoost, and pandas official documentation; plus an independent senior-ML-engineer review pass.
- **Verified examples where AI advice was wrong or misleading and how each was caught:**
  1. **Unmatured June training window:** Initial planning proposed training through June 2026 to validate on July–August 2026. Checking `snapshot_date + 60 days <= scoring_date` revealed `2026-06-01 + 60 days = 2026-07-31 > 2026-07-01`, meaning June labels are not matured on July 1. Enforcing `get_matured_training_mask()` created the June gap (`Jan–May -> Jul–Aug`) and capped the final fit at `Jan–Jul`.
  2. **Confounded ticket-note ablation & missing hard CLI cap:** The initial `src/features.py` left `has_ticket_note` inside `STRUCTURED_NUMERIC_BASE` even when `include_text=False` (confounding presence with "no ticket note"), `predict.py` lacked a hard 400-call upper bound when `--max-calls > 400` was passed, and `explain.py` merged note presence with text tokens and did not recompute `has_ticket_note` when permuting `last_ticket_note`. Catching these led to isolating the 3-way ablation (`0.4080` → `0.4885` → `0.5850` PR-AUC), adding `select_production_call_list` capped at `400`, adding the July-only sensitivity check, and implementing joint permutation + separated attributions.
  3. **Parquet assumption & explanation formatting:** `train.py` initially called `to_parquet` without `pyarrow` installed (replaced with `joblib`), and `explain.py` initially mis-formatted `contract_type_annual` and surfaced `<MISSING>` TF-IDF baseline offsets as positive drivers (both caught from script output and corrected).

---

## Demo Video & Viva Reference Notes

- **3–5 Minute Demo Talking Points:**
  1. *0:00–0:45:* Business rule (`3200p - 300 > 0`), audit summary, and leakage proof (`02_leakage_evidence.png` & `06_monthly_charge_shift.png`).
  2. *0:45–1:45:* Temporal validation (`snapshot + 60 days <= scoring_date`), June gap, and why Jul–Aug is a retrospective model-selection set alongside the July-only sensitivity check (`reports/july_sensitivity.csv`).
  3. *1:45–2:45:* Controlled 3-way ticket ablation (`0.4080 → 0.4885 → 0.5850` PR-AUC) and why shift-robust Logistic Regression outperformed LightGBM & XGBoost (`0.1045` Brier, uncalibrated retained).
  4. *2:45–3:45:* Net-value curve (`₹573,200` vs `₹81,209` random on OOT), hard 400-call CLI enforcement (`predict.py`), and 3 customer call explanations.
- **Key Viva Answers:**
  - *3-way note ablation:* Separating `has_ticket_note` (`+0.0805` PR-AUC) from TF-IDF semantics (`+0.0965` PR-AUC) proves both presence and content carry signal, while documenting the fallback (`exp_ablation_A_note_free`) if ticket timestamps are unavailable in production.
  - *Label maturation limitation:* `Jan–Jul` fits only September-matured labels, while Jul–Aug selection includes August outcomes (matured Sep 30), making selection retrospective offline rather than a pristine Sep 1 simulation.
  - *Calibration & optimizer:* Probability threshold `0.09375` depends directly on calibrated probabilities; earlier-OOF checks showed raw LogReg already had the best Brier score (`0.1045`), and `select_production_call_list` hard-caps calls at `400` using exported rounded probabilities so CSV ranks and contacts match.
