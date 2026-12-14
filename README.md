# ChurnGuard — Broadband Customer Churn Prediction & Retention Optimization

End-to-end machine learning pipeline for **NetSwift Broadband** (HSR Hi-Tech Solutions ML Intern Assignment) to predict 60-day customer churn (`churned_next_60d`) and select a profit-maximizing retention call list (`<= 400` calls across September–October 2026).

---

## 1. Business Problem & Retention Economics

NetSwift Broadband takes monthly snapshots of active customers and tracks whether each customer cancels within the next 60 days. For the two-month test horizon (`2026-09-01` and `2026-10-01`, `4,000` customers), the retention team has a global budget of **at most 400 calls**.

| Business Parameter | Value |
|---|---:|
| Cost per retention call + discount offer | ₹300 |
| Retention success rate (for true would-be churners) | 40% |
| Value of retaining one customer (~12 months margin) | ₹8,000 |
| Expected gross return per true churner called | `0.40 × ₹8,000 = ₹3,200` |
| Expected net value for predicted churn probability `p` | `3200 * p - 300` |
| Break-even churn probability (`3200 * p - 300 > 0`) | `300 / 3200 = 0.09375` (**9.375%**) |

Customers are ranked by predicted probability `p` descending (with a deterministic stable tie-breaker preserving input order), filtered to strictly positive expected value (`p > 0.09375`), and truncated to at most 400 calls.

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
│   ├── features.py               # Reusable sklearn Pipeline / ColumnTransformer
│   ├── evaluate.py               # 60-day maturation enforcement & ranking/value metrics
│   ├── optimize.py               # Call-list optimizer (3200*p - 300 > 0, <= 400 cap)
│   ├── calibrate.py              # Earlier-OOF Platt & Isotonic calibration checks
│   ├── train.py                  # OOT model-selection benchmarks & final model save
│   └── explain.py                # Permutation importance, value curve, 3 explanations, segments
├── models/
│   ├── best_model.joblib         # Saved production pipeline (< 0.01 MB)
│   └── model_metadata.json       # Training cutoff, feature flags, OOT metrics
├── reports/
│   ├── figures/                  # EDA, calibration, net-value, and driver plots
│   ├── data_audit.csv
│   ├── experiments.csv
│   ├── model_results.csv
│   ├── segment_results.csv
│   └── customer_explanations.json
├── tests/
│   ├── test_cleaning.py
│   └── test_optimizer.py
├── predict.py                    # Fresh-process CLI scoring script
├── predictions.csv               # 4,000 test predictions (customer_id,churn_probability,contact)
├── requirements.txt              # Pinned Python 3.12 dependencies
├── .gitignore
└── README.md
```

### Environment Setup & Exact Run Commands

1. Place `train.csv` and `test.csv` inside `data/` (excluded from Git via `.gitignore`).
2. Install pinned dependencies (Python 3.10+, tested on Python `3.12.10`):

```bash
pip install -r requirements.txt
```

3. Run the audit, training/calibration, inference, explainability, notebook execution, and tests from the repository root:

```bash
python -m src.audit
python -m src.train
python predict.py --input data/test.csv --output predictions.csv
python -m src.explain
python -m pytest -v
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

*Note on inference budget for arbitrary conforming CSVs:* `predict.py` applies `min(max_calls, len(df))` (default `max_calls=400`, configurable via `--max-calls`) so batch calls never exceed the global cap or input row count.

---

## 3. Data Audit & Cleaning

All snapshot dates in `train.csv` (`2026-01-01`–`2026-08-01`) and `test.csv` (`2026-09-01`–`2026-10-01`) were programmatically verified to be valid first-of-month dates (`0` invalid dates). Full machine-readable counts are in [reports/data_audit.csv](reports/data_audit.csv).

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
| Missing `last_ticket_note` | 8,357 | 8,240 | 2,698 | Filled with `""` + `has_ticket_note` indicator; non-empty in **32.55%** of test rows (`31.33%` dedup train), evaluated via ablation. |
| Overlapping `customer_id` (train vs test) | 50 | 50 | 50 | `0/50` share `signup_date` (ID collisions); `customer_id` excluded from all features, retained only for output alignment. |

---

## 4. Exploratory Analysis (6 Charts + Takeaways)

1. **Target & Monthly Trend** ([01_target_and_monthly_trend.png](reports/figures/01_target_and_monthly_trend.png)): Overall deduplicated churn is **18.54%** (2,225/12,000), holding steady between 16.0% and 19.9% across Jan–Aug 2026.
2. **Leakage Proof** ([02_leakage_evidence.png](reports/figures/02_leakage_evidence.png)): `final_bill_amount` (100% churn when present) and `retention_offer_sent=1` (86.7% churn) are post-event/cancel-request signals absent in `test.csv`.
3. **Contract, Plan & Autopay** ([03_churn_by_contract_plan_autopay.png](reports/figures/03_churn_by_contract_plan_autopay.png)): Month-to-month contracts (25.0%), Business plans (28.8%), and non-autopay accounts (21.8%) churn at 1.5x–2.4x the rate of annual (10.5%) or autopay (14.5%) customers.
4. **Service Friction** ([04_churn_by_service_friction.png](reports/figures/04_churn_by_service_friction.png)): Churn rises steeply with >10h outages (37.4%), 4+ support tickets (39.0%), slowest-quartile speeds (23.0%), and 3+ late payments (30.2%).
5. **Support Ticket Notes** ([05_churn_by_ticket_note.png](reports/figures/05_churn_by_ticket_note.png)): Six complaint/cancel-intent ticket notes carry 60.8%–70.7% churn vs 11.1%–15.9% for routine or missing notes, and are present in 32.55% of test snapshots.
6. **Monthly Charge Shift** ([06_monthly_charge_shift.png](reports/figures/06_monthly_charge_shift.png)): Sep–Oct 2026 (`test.csv`) reflects an ~8% tariff hike across every plan tier (mean ₹945.58 → ₹1,027.61), while within-plan correlation between `monthly_charge` and churn is near zero (`-0.008` to `+0.058`).

---

## 5. Temporal Validation Strategy (60-Day Label Maturation)

Because `churned_next_60d` records cancellations over the 60 days following `snapshot_month`, a snapshot's label is only observed when `snapshot_date + 60 days <= scoring_date`. Random splitting would leak future cohorts and ignore the two-month deployment horizon.

| Split | Snapshots | Rows (Dedup) | Purpose |
|---|---|---:|---|
| **Training** | Jan–May 2026 | 7,487 | Outcomes matured by `2026-07-01` (`2026-05-01 + 60d = 2026-06-30`) |
| **Maturation Gap** | June 2026 | 1,436 | Excluded (`2026-06-01 + 60d = 2026-07-31 > 2026-07-01`) |
| **OOT Model-Selection Set** | Jul–Aug 2026 | 3,077 | Out-of-time comparison of models, ablations & calibrators (`542` churners, `17.61%`) |
| **Final Production Fit** | Jan–Jul 2026 | 10,456 | Strictly matured by `2026-09-01` (`2026-07-01 + 60d = 2026-08-30`; Aug excluded for zero lookahead) |
| **Hidden Test** | Sep–Oct 2026 | 4,000 | Scored via `predict.py` |

*Note on final fit:* Training on **Jan–Jul** (`10,456` rows) strictly preserves zero lookahead as of `2026-09-01`. An offline refit through August would add 1,544 rows (maturing before Oct 1) at the cost of 1 month of lookahead relative to Sep 1; we retain the strict Jan–Jul fit.

---

## 6. Model Results, Ticket-Note & Charge-Shift Ablations

All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `TfidfVectorizer`) was fitted strictly on the training split. Metrics below are measured on the **Jul–Aug 2026 OOT Model-Selection Set** (`n=3,077`, proportional 10% call cap `K=308`; PR-AUC is Average Precision).

| Experiment | Model Family | Ticket Notes | Raw Charge | ROC-AUC | PR-AUC | Brier | Prec@308 | Rec@308 | Label Net (₹) | Test Mean `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_01_baseline_logreg` | LogisticRegression (basic) | No | Yes | 0.7593 | 0.4077 | 0.1252 | 0.5065 | 0.2878 | 406,800 | 0.1827 |
| `exp_02_logreg_structured_eng` | LogisticRegression (eng.) | No | Yes | 0.7955 | 0.4882 | 0.1174 | 0.5942 | 0.3376 | 493,200 | 0.1889 |
| `exp_03_lgbm_structured` | LightGBM (eng.) | No | Yes | 0.7895 | 0.4558 | 0.1196 | 0.5584 | 0.3173 | 458,000 | 0.1888 |
| `exp_04_xgb_structured` | XGBoost (eng.) | No | Yes | 0.7907 | 0.4648 | 0.1188 | 0.5747 | 0.3266 | 474,000 | 0.1892 |
| `exp_07_lgbm_with_notes` | LightGBM + TF-IDF | Yes | Yes | 0.8247 | 0.5616 | 0.1069 | 0.6461 | 0.3672 | 544,400 | 0.1884 |
| `exp_08_lgbm_notes_shift_robust` | LightGBM + TF-IDF | Yes | **No** | 0.8237 | 0.5631 | 0.1067 | 0.6656 | 0.3782 | 563,600 | 0.1849 |
| `exp_09_xgb_notes_shift_robust` | XGBoost + TF-IDF | Yes | **No** | 0.8239 | 0.5614 | 0.1067 | 0.6753 | 0.3838 | 573,200 | 0.1851 |
| `exp_05_logreg_with_notes` | LogisticRegression + TF-IDF | Yes | Yes | **0.8310** | **0.5856** | **0.1045** | 0.6688 | 0.3801 | 566,800 | 0.1891 |
| **`exp_06_logreg_notes_shift_robust` (Final)** | **LogisticRegression + TF-IDF** | **Yes** | **No** | **0.8308** | **0.5850** | **0.1045** | **0.6753** | **0.3838** | **573,200** | **0.1859** |

- **Why plain accuracy is a poor metric:** Predicting "never churn" achieves **81.46%** accuracy on deduplicated train (`82.39%` on Jul–Aug OOT) while catching zero churners (`₹0` value). Moreover, retention economics (`₹300` cost vs `₹3,200` return on a true churner) are strongly asymmetric—ranking quality in the top decile (`PR-AUC`, `Precision@K`) and well-calibrated probabilities near `0.09375` matter far more than a 0.50 accuracy threshold.
- **Why Logistic Regression + TF-IDF outperformed GBDTs:** The underlying churn risk is largely smooth and additive across operational metrics and sparse n-gram ticket phrases; regularized linear weights combine sparse TF-IDF bigrams cleanly without greedy tree overfitting on 7,487 rows.
- **Charge-shift ablation:** Dropping raw `monthly_charge` and charge-ratio features (`exp_06` vs `exp_05`) improved OOT `Precision@308` (`0.6753` vs `0.6688`, `+₹6,400` label net value) while removing upward test probability drift (`0.1859` vs `0.1891`, compared to `0.1831` OOT / `0.1854` train).
- **Ticket-note ablation:** Adding `last_ticket_note` TF-IDF (`exp_06` vs `exp_02`) increased OOT ROC-AUC by `+0.0353`, PR-AUC by `+0.0968`, and label-conditioned net value by `+₹80,000` (`K=308`). Availability at scoring time is supported by 32.55% non-empty notes in `test.csv`.

### Calibration Check (Bonus)

Platt scaling and Isotonic regression were fitted strictly on **3,024 earlier matured out-of-fold rows** (`2026-04-01` trained on Jan; `2026-05-01` trained on Jan–Mar) and evaluated untouched on Jul–Aug ([07_calibration_reliability.png](reports/figures/07_calibration_reliability.png)):

| Method | ROC-AUC | PR-AUC | Brier Score | Prec@308 | Expected Net (₹) | Label Net (₹) |
|---|---:|---:|---:|---:|---:|---:|
| **None (Raw LogReg) — Retained** | **0.8308** | **0.5850** | **0.1045** | **0.6753** | 630,543 | **573,200** |
| Platt Scaling (OOF) | 0.8308 | 0.5850 | 0.1049 | 0.6753 | 654,042 | 573,200 |
| Isotonic Regression (OOF) | 0.8275 | 0.5582 | 0.1069 | 0.6688 | 680,903 | 566,800 |

Raw Logistic Regression already achieved the lowest Brier score (`0.1045`) and closest alignment between probability-expected and label-conditioned net value, so no post-hoc distortion was added.

---

## 7. Business Decision & Net Value Comparison

- **Policy on Jul–Aug OOT Selection Set (`3,077` rows, 10% proportional budget `K=308`):**
  - Model calls `308` customers (`min p` well above `0.09375`), catching **208 true churners** (`Precision@308 = 67.53%`, `Recall@308 = 38.38%`).
  - **Label-conditioned net value:** `208 × ₹3,200 − 308 × ₹300` = **₹573,200** (probability-based expected net: **₹630,543**).
  - **Equal-budget random benchmark (`K=308` at 17.61% OOT churn):** `308 × (0.1761 × ₹3,200 − ₹300)` = **₹81,209**.
  - **Net lift over random:** **+₹491,991** (**7.06×** the random return). *(Sensitivity note: calling `K=400` on the smaller `3,077`-row OOT set—a 13.0% contact rate—yields `₹664,000` label-conditioned net value at `61.25%` precision; see [08_net_value_curve.png](reports/figures/08_net_value_curve.png).)*
- **Final Test Call List (`predictions.csv`, `4,000` rows):**
  - **400 customers** selected (`contact = 1`, `churn_probability` range `0.5394` to `0.9823`, median `0.7406`, mean across all 4,000 rows `0.1855`).
  - **Model-estimated expected net value:** **₹826,275** across the 400 calls (vs ~`₹117,312` for 400 random calls if test churn equals the 18.54% deduplicated training prevalence; **hidden test labels are unknown** and actual retention depends on the 40% save-rate assumption holding in practice).

---

## 8. Global Drivers, Individual Explanations & Segment Check

### Global Drivers ([09_global_drivers.png](reports/figures/09_global_drivers.png))
Top raw-column permutation importances (mean PR-AUC drop on Jul–Aug OOT):
1. `last_ticket_note` (`0.1266`)
2. `contract_type` (`0.0553`) — `month-to-month` increases risk vs `annual`
3. `support_tickets_90d` (`0.0279`)
4. `late_payments_12m` (`0.0266`)
5. `outage_hours_90d` (`0.0221`), followed by `tenure_months`, `plan_type` (`Business` highest), `avg_speed_mbps`, `days_since_last_login`, and `autopay`.

### 3 Individual Customer Explanations (from `predictions.csv`, `contact = 1`)
*(Statistical model attributions from [reports/customer_explanations.json](reports/customer_explanations.json), not proven causal effects.)*

1. **`NS480582`** (`2026-09-01`, Delhi, Premium / month-to-month, tenure 20m) — **98.2% risk** (expected net **₹2,843**):
   - *Drivers:* `last_ticket_note = 'Billing dispute - charged twice'`, `days_since_last_login = 73.0`, `support_tickets_90d = 3`, `late_payments_12m = 2`.
   - *Manager note:* Resolve the duplicate-billing complaint immediately with an account credit and offer a multi-month loyalty discount / annual price lock.
2. **`NS744148`** (`2026-10-01`, Patna, Standard / month-to-month, tenure 33m) — **90.9% risk** (expected net **₹2,609**):
   - *Drivers:* `late_payments_12m = 5`, `support_tickets_90d = 6`, `outage_hours_90d = 18.5`, `contract_type = month-to-month`.
   - *Manager note:* Lead with proactive line/router diagnostics and a service-reliability credit before pitching a retention offer.
3. **`NS311868`** (`2026-09-01`, Ranchi, Premium / month-to-month, tenure 7m) — **75.7% risk** (expected net **₹2,121**):
   - *Drivers:* `last_ticket_note = 'Moving to another city next month'`, `contract_type = month-to-month`, `tenure_months = 7.0`, `autopay = 0.0`.
   - *Manager note:* Offer a zero-fee relocation transfer (if moving within NetSwift coverage) or temporary pause option rather than a standard speed/price pitch.

### Segment Performance Check (Bonus — [reports/segment_results.csv](reports/segment_results.csv))
Across all 7 named cities (`n=401`–`455` per city on OOT), ROC-AUC stayed between **0.8124** (Delhi) and **0.8597** (Ranchi), with `"Unknown"` city (`n=89`, only 11 churners) at `0.7937` due to small sample size. Across age groups (`18–29`, `30–44`, `45+`), ROC-AUC remained uniform (`0.8311`–`0.8329`). Because individual city/missing slices have limited positive counts (11–87 churners), these numbers are descriptive rather than formal fairness guarantees.

---

## 9. Limitations & Next Steps

- **Ticket-note timing assumption:** We assume `last_ticket_note` is populated prior to the snapshot scoring moment (supported by 32.55% presence in `test.csv`). If any note is logged concurrently with cancellation intent, real-time deployment lag should be audited.
- **Pricing shift:** Test bills jumped ~8% across plans; dropping raw `monthly_charge` stabilized test probability calibration, though true behavioral price elasticity after a tariff hike cannot be observed from historical pre-hike labels.
- **Uniform uplift assumption:** The business rule assumes a flat 40% save rate and ₹8,000 margin across all plans (even though Business bills ₹2,500+/mo vs Basic ₹500/mo). Next step: run a randomized holdout A/B test on called vs uncalled high-risk cohorts to estimate heterogeneous treatment uplift by plan and complaint type.

---

## 10. Bonus Tasks Status

- **Completed:** Ticket-note TF-IDF ablation, earlier-OOF probability calibration + reliability plot (`07_calibration_reliability.png`), `8` passing `pytest` unit tests (`tests/test_cleaning.py`, `tests/test_optimizer.py`), city/age segment check (`reports/segment_results.csv`), and CSV experiment log (`reports/experiments.csv`).
- **Not implemented:** Streamlit dashboard (`streamlit` not installed in environment), FastAPI endpoint, Docker container.

---

## AI & Resources Used

- **Tools used:** Antigravity IDE / Gemini AI assistant for data-audit scripting, modular `src/` refactoring, matplotlib figure generation, `pytest` boilerplate, and README drafting; official scikit-learn, LightGBM, XGBoost, and pandas documentation.
- **Verified example where AI advice was wrong/misleading and how it was caught:**
  1. **Unmatured June training window:** Early planning proposed training through June 2026 (`Jan–Jun`) to validate on July–August 2026. Checking `snapshot_date + 60 days <= scoring_date` revealed that `2026-06-01 + 60 days = 2026-07-31 > 2026-07-01`, so June snapshots would not yet have matured 60-day labels on July 1. We enforced `get_matured_training_mask()` across every fold, creating the June gap (`Jan–May -> Jul–Aug`) and stopping the final fit at `Jan–Jul` for `2026-09-01` scoring.
  2. **Parquet dependency assumption & label formatting:** During implementation, `train.py` initially called `to_parquet` (assuming `pyarrow` was installed, which failed on run and was replaced with `joblib`), and `explain.py` initially split `contract_type_annual` on the first underscore (`contract = type_annual`) and displayed the protective `annual` one-hot column name even for `month-to-month` rows—caught by inspecting script output and fixed via explicit column-prefix mapping.

---

## Demo Video & Viva Reference Notes

- **3–5 Minute Demo Talking Points:**
  1. *0:00–0:45 — Business Problem & Leakage Catch:* Show `02_leakage_evidence.png` (`final_bill_amount` & `retention_offer_sent` trap) and `06_monthly_charge_shift.png` (+8% test hike).
  2. *0:45–1:45 — Strict Temporal Validation:* Explain `snapshot + 60 days <= scoring_date`, why June is a gap, and why `Jan–Jul` feeds `test.csv`.
  3. *1:45–2:45 — Model & Ablation Results:* Walk through `reports/experiments.csv` (Baseline `0.4077` PR-AUC → Structured `0.4882` → Notes + Shift-Robust LogReg `0.5850`, beating LightGBM `0.5631` and XGBoost `0.5614`).
  4. *2:45–3:45 — Business Value & Live Predictions:* Show `08_net_value_curve.png` (`₹573,200` vs `₹81,209` random on OOT), run `python predict.py --input data/test.csv --output predictions.csv`, and walk through the 3 real customer call explanations.
- **Viva Code Walkthrough:**
  - `src/clean.py`: `clean_dataframe(..., is_train)` deduplicates train only, repairs negative `tenure_months` from dates, replaces `age` sentinels (`0`/`999`), normalizes `city`/`autopay`, and unconditionally drops leakage columns.
  - `src/features.py`: `FeatureEngineer` + `ColumnTransformer` fit medians/OHE/TF-IDF strictly on training rows (`include_raw_charge=False` avoids tariff-shift drift).
  - `src/optimize.py`: `select_call_list` enforces `3200*p - 300 > 0` (`p > 0.09375`) with deterministic stable `mergesort` up to `400`.
