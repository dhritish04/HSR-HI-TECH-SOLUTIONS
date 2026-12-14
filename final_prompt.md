# Final Prompts Used — ChurnGuard

This file records the final implementation and review prompts used during development of the **ChurnGuard** assignment for transparency and technical-viva reference.

---

## 1. Master Implementation Prompt (with Chronological & Packaging Refinements)

- **Role & Ground Rules:** Build an original, reproducible ML internship assignment for HSR Hi-Tech Solutions (`ChurnGuard — Customer Churn Prediction and Retention Optimization`) using only the supplied brief, `data/train.csv` (12,180 raw rows, Jan–Aug 2026), and `data/test.csv` (4,000 rows, Sep–Oct 2026). Use Python 3.12, `pandas`, `NumPy`, `scikit-learn`, `LightGBM`, and `XGBoost` (since `catboost` was not installed), fixed random seeds (`42`), and pinned dependencies in `requirements.txt`.
- **Business Economics:**
  - `expected_net_value(p) = 0.40 * 8000 * p - 300 = 3200*p - 300`
  - `break_even_probability = 300 / 3200 = 0.09375` (9.375%)
  - Rank by `p` descending with deterministic stable tie-breaking, select strictly positive expected-value rows (`p > 0.09375`), truncate to a single global cap of `<= 400` calls across both test months, and preserve original test row order and `customer_id`s.
- **Temporal Maturation Refinements:**
  1. Verify the snapshot date convention (`snapshot_month` dated on the 1st of each month) and enforce `snapshot_date + 60 days <= scoring_date` in every training fold, calibration step, and final fit (`Jan–May` train → `Jun` gap → `Jul–Aug` selection; `Jan–Jul` final fit for `2026-09-01` scoring).
  2. Treat `Jul–Aug` as a retrospective out-of-time model-selection set, and fit Platt/Isotonic calibrators strictly on earlier matured out-of-fold predictions (`Apr–May` inside `Jan–May`).
  3. Configure `.gitignore` to ignore raw `data/` and arbitrary CSVs while explicitly allowing `predictions.csv` and derived report CSVs under `reports/`, and pin `nbformat`, `nbconvert`, and `ipykernel` for reproducible notebook execution.

---

## 2. Final Improvement, Submission-Readiness & Dashboard Prompt

1. **Preserve & Verify Baseline:** Inspect Git status, dependency versions, and existing artifacts before edits; verify reproducibility of all 4,000 predictions and 400 contacts.
2. **Isolate 3-Way Support-Ticket Feature Ablation:** Separate `has_ticket_note` presence, TF-IDF semantic note features, and raw `monthly_charge`/ratio features into independent flags (`include_note_presence`, `include_text`, `include_raw_charge`). Run controlled comparisons across Configuration A (completely note-free), Configuration B (presence only), and Configuration C (full ticket features), plus raw-charge on/off comparisons holding ticket features fixed. Document the as-of availability assumption for `last_ticket_note` and Configuration A as the safe fallback.
3. **Clarify Temporal Model Selection & Deployment Realism:** Distinguish fit-time label eligibility (`Jan–Jul`) from retrospective OOT model selection (`Jul–Aug`, where August labels mature Sep 30), and add a July-only selection sensitivity check (`reports/july_sensitivity.csv`) alongside August retrospective evaluation.
4. **Enforce Hard 400-Call Cap & Rounding Consistency:** Enforce `min(400, max(int(max_calls), 0), len(probs))` in production selection (`select_production_call_list` & `predict.py`), round exported probabilities before selection so CSV ranks and contact decisions stay consistent, and add `pytest` coverage for `--max-calls 500`, zero budget, oversized inputs, tied/break-even/invalid probabilities, and leakage-column poisoning.
5. **Documentation & Explainability Polish:** Jointly permute `last_ticket_note` and `has_ticket_note` on the Jan–May OOT pipeline, report `has_ticket_note` presence separately from `last_ticket_note text` in `reports/customer_explanations.json`, refine EDA leakage and value-curve visuals, normalize line endings via `.gitattributes`, and synchronize `README.md`.
6. **Interactive Streamlit Dashboard (`app.py`):** Build a 4-page analytics interface (`Overview`, `Model Analytics`, `Customer Intelligence`, `Retention Optimizer` with `0–400` live budget slider and ad-hoc CSV export) backed strictly by saved artifacts and real outputs, styled with a cohesive multi-color palette (avoiding plain black-and-white) via `.streamlit/config.toml` and Altair themes.
