# Technical Documentation — Customer Churn Prediction and Risk Analysis System

This report documents the complete ML lifecycle of the system, with all
findings and metrics taken from **actual executed runs** of the code in this
repository.

---

## 1. Complete ML lifecycle

```
Acquisition → Validation → Cleaning → EDA → Feature engineering →
Preprocessing (ColumnTransformer) → Stratified split (train/val/test) →
Tuning (RandomizedSearchCV, 5-fold stratified) → Threshold selection
(validation, F1.5) → Final test evaluation → Model selection (PR-AUC) →
Serialisation (Joblib + JSON metadata) → Inference interface + API →
Explainability (SHAP) → Tests → Monitoring plan
```

Every stage is a separate module under `src/`, wired together by
`scripts/train_and_report.py`. Fixed `RANDOM_STATE = 42` governs every
stochastic step.

## 2. Dataset selection rationale

The IBM Telco Customer Churn dataset was chosen because it is:

1. **Public and stable** — published by IBM, mirrored on GitHub and Kaggle,
   so any reviewer can re-download it.
2. **Realistic in shape** — 7,043 customers × 21 columns with a mix of
   demographic, contractual and billing features, including the classic
   quality issue of blank strings in `TotalCharges`.
3. **Imbalanced (26.5 % churn)** — which exercises the class-imbalance
   handling the assessment requires.
4. **Clean enough to model, dirty enough to clean** — one genuine defect
   (11 blank `TotalCharges`), no duplicates, no nulls.

Acquisition: `src/data_loader.py` checks `data/raw/`, downloads from the IBM
GitHub mirror when absent (optional Kaggle API path), validates shape/columns/
target, and raises typed errors (`DataUnavailableError`, `DataValidationError`).
Verified shape: **7,043 × 21**, churn split **5,174 No / 1,869 Yes**.

## 3. Data cleaning

| Issue found | Handling | Why this is leakage-safe |
|---|---|---|
| 11 blank `TotalCharges` strings | Coerced with `pd.to_numeric`, blanks → `0.0` | Deterministic rule: those rows all have `tenure = 0` (no bill posted yet). No statistic is computed from other rows. |
| `TotalCharges` stored as string | Converted to `float64` | Type correction only. |
| Target as Yes/No strings | Mapped to 1/0 | Required by scikit-learn. |
| Potential whitespace/case variants | `str.strip()` on all text columns | Canonicalisation; `identify_inconsistent_categories()` reports any merge (result: none). |
| `customerID` identifier | Dropped during feature engineering | A unique key cannot generalise and would leak row identity. |

Validation helpers also assert plausible numeric ranges
(`validate_numerical_ranges`): tenure 0–100, MonthlyCharges 0–200,
TotalCharges 0–20,000 — all pass on this dataset.

## 4. EDA findings (all computed from the data)

Overall churn rate: **26.54 %** (1,869 / 7,043). No IQR outliers in
`tenure`, `MonthlyCharges` or `TotalCharges`; no duplicates; no nulls after
cleaning.

**Seven key insights:**

1. **Month-to-month contracts dominate churn** — 42.71 % churn
   (3,875 customers) vs 11.27 % one-year and 2.83 % two-year. The commitment
   length is the single strongest behavioural separator.
2. **Electronic-check payers churn most** — 45.29 % vs 15.24 % (credit card),
   16.71 % (bank transfer), 19.11 % (mailed check). Automatic payments correlate
   with retention.
3. **Fiber-optic customers churn far more** — 41.89 % vs 18.96 % (DSL) and
   7.40 % (no internet). Note this likely mixes price sensitivity with service
   quality perception — correlation, not causation.
4. **Senior citizens churn at ~1.8× the rate** — 41.68 % vs 23.61 %.
5. **Lack of tech support strongly predicts churn** — 41.64 % without vs
   15.17 % with tech support (among customers with internet).
6. **Gender has no meaningful effect** — 26.92 % (F) vs 26.16 % (M); the model
   should treat it as noise, and SHAP confirms low importance.
7. **Short tenure = high churn** — churn rate falls monotonically across
   tenure groups 0-12 → 72+ months.

Concepts documented for the assessment: *data leakage* (any preprocessing
fitted before splitting leaks test information), *multicollinearity*
`tenure × TotalCharges × MonthlyCharges` are mechanically related —
Pearson r(tenure, TotalCharges) is strongly positive, which is why we keep
`AverageChargesPerMonth` but do not polynomial-expand), *class imbalance*
(26.5 % minority), *outliers* (none by IQR), and *dataset limitations*
(single-company snapshot, no temporal dimension).

## 5. Feature engineering

Seven derived features, each with a stated business rationale (see
`src/feature_engineering.py` docstrings):

| Feature | Definition | Rationale |
|---|---|---|
| TenureGroup | Bins: 0-12, 13-24, 25-48, 49-72, 72+ | Captures the step-like churn/tenure relationship for linear models |
| AverageChargesPerMonth | TotalCharges / max(tenure,1) | Normalises lifetime spend by tenure; differs from MonthlyCharges due to discounts/proration |
| NumberOfAdditionalServices | Count of 6 add-ons adopted | Adoption depth as a stickiness proxy |
| CustomerServiceAdoptionCount | Count of 4 support services | Support services proxy switching cost |
| HasInternetService | InternetService ≠ No | Isolates the "no internet" baseline segment |
| IsMonthToMonth | Contract = Month-to-month | Direct encoding of the strongest behavioural signal |
| HighMonthlyCharges | MonthlyCharges ≥ median (of input data) | Simple interpretable risk flag for linear models |

No target-derived features are used; `customerID` is dropped.

## 6. Preprocessing

`src/preprocessing.py` builds a `ColumnTransformer`:

- **Numeric (6):** `StandardScaler` (Logistic Regression/SVM pipeline) or
  passthrough (tree pipeline).
- **Binary (4):** passthrough (already 0/1).
- **Ordinal (2):** `OrdinalEncoder` with explicit business ordering —
  `Contract` (Month-to-month < One year < Two year), `TenureGroup`
  (0-12 < 13-24 < 25-48 < 49-72 < 72+). Unknown → -1.
- **Nominal (14):** `OneHotEncoder(handle_unknown="ignore")` → 38 columns.
- **Output:** 50 model features.

**Standardisation vs normalisation:** standardisation (zero mean, unit
variance) is used because SVM and Logistic Regression optimise loss functions
sensitive to feature scale; min-max normalisation is more outlier-sensitive.
**One-hot vs label encoding:** one-hot avoids inventing an order for nominal
variables; label/ordinal encoding is used only where a genuine order exists.
**Why scaling matters for SVM/LogR:** the RBF kernel and L2 regularisation
both depend on Euclidean distances — unscaled `TotalCharges` (0–8,684) would
dominate `tenure` (0–72) and effectively disable the regularisation of small
features.

## 7. Class imbalance handling

Three complementary mechanisms:

1. **Stratified splitting** — train/val/test each preserve the 26.5 % churn
   rate (4,929 / 1,057 / 1,057 rows).
2. **SMOTE** — applied *only inside* the training pipeline for Logistic
   Regression and Decision Tree (via `imblearn.Pipeline`, so cross-validation
   clones resample within folds only). Never on validation/test.
3. **`class_weight="balanced"`** — used by Random Forest and SVM; reweights
   the loss so misclassifying a churner costs more.

Selection and evaluation emphasise **PR-AUC, F1 and recall** rather than
accuracy — a majority-class predictor would score 73.5 % accuracy while
catching zero churners.

## 8. Model development and hyperparameter tuning

All models: `RandomizedSearchCV` with **5-fold stratified CV**, scoring =
`average_precision` (PR-AUC), refit on the full training split. The validation
set is used **only** for threshold selection; the test set is used **only**
for the final report.

| Model | Search space | Best params | Tuning time |
|---|---|---|---|
| Logistic Regression | C ∈ {0.01,0.1,1,10}, class_weight ∈ {None, balanced} | C=1.0, class_weight=None | ~13 s |
| Decision Tree | max_depth ∈ {3,5,8,12,None}, min_samples_split ∈ {2,5,10}, min_samples_leaf ∈ {1,2,4,8} | depth=8, leaf=8, split=2 | ~6 s |
| Random Forest | n_estimators ∈ {100,200,400}, depth ∈ {8,12,16,None}, split ∈ {2,5,10}, leaf ∈ {1,2,4} | 100 trees, depth=8, leaf=4, split=2 | ~62 s |
| SVM | C ∈ {0.1,1,10}, kernel ∈ {rbf, linear}, gamma=scale | linear, C=0.1 | ~27 s |

**Design notes:**

- **SVM probability estimation:** instead of `SVC(probability=True)`
  (internal 5-fold CV per fit — measured to be impractically slow here), the
  pipeline wraps `SVC(probability=False)` in `CalibratedClassifierCV(cv=3,
  method="sigmoid")`. This satisfies the calibration requirement, produces
  well-behaved probabilities, and is ~10× faster.
- **Why not a neural network:** with 50 features and 4,929 training rows, a
  tabular deep net adds parameters without adding signal — published Telco
  benchmarks show MLPs at or below tuned Random Forest performance, and the
  model would be far less interpretable. TensorFlow is left commented out in
  `requirements.txt` with this justification.
- Tree models get **unscaled** features (scale-invariant); LR/SVM get
  **scaled** features.

## 9. Model comparison and evaluation metrics

Full tables (real outputs) are in `reports/evaluation_report.md`. Headlines on
the untouched test set (1,057 rows):

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| RandomForest | 0.3826 | 0.7039 | 0.4687 | 0.8821 | 0.6121 | **0.8476** | **0.6507** |
| SVM | 0.4715 | 0.7616 | 0.5350 | 0.7643 | **0.6294** | 0.8423 | 0.6320 |
| LogisticRegression | 0.4404 | 0.7200 | 0.4837 | 0.8464 | 0.6156 | 0.8447 | 0.6314 |
| DecisionTree | 0.2331 | 0.6689 | 0.4368 | 0.8643 | 0.5803 | 0.8137 | 0.5846 |

Metric semantics (as implemented in `src/evaluate.py::compute_metrics`):

- **TP/FP/FN/TN:** TP = churner correctly flagged (retention offer is well
  aimed); FN = churner missed (revenue lost, the expensive error); FP =
  non-churner contacted (wasted campaign budget); TN = correctly left alone.
- **Accuracy** is misleading here: 73.5 % is achievable by predicting
  "never churn".
- **Recall** matters because a missed churner is unrecoverable revenue.
- **Precision** matters because every false positive costs a retention offer.
- **F1** balances the two; **F1.5** tilts toward recall for this business.
- **ROC-AUC** measures ranking quality across all thresholds (class-distribution
  agnostic); **PR-AUC** focuses on the minority class and is stricter under
  imbalance — which is why it drives model selection.

## 10. Model selection and threshold selection

- **Selected model: RandomForest** — highest PR-AUC (0.6507) and ROC-AUC
  (0.8476), i.e. the best threshold-independent ranking. SVM's F1 at its own
  threshold (0.6294) is marginally higher than RF's (0.6121), but the
  difference is within split noise, SVM's overall ranking is worse, and RF
  also delivers the highest recall (0.8821) — the priority for the churn use
  case. This trade-off is documented rather than hidden.
- **Threshold: 0.3826** — selected by maximising F1.5 on the *validation*
  set only. The business logic: at 0.5 we would miss churners whose true
  probability sits between 0.38 and 0.5; the validation curve shows the
  recall gain outweighs the precision loss up to that point.
- **Final confusion matrix:** TN=497, FP=280, FN=33, TP=247 → we catch
  247/280 = 88.2 % of actual churners, at the cost of 280/(247+280) = 46.9 %
  wasted contacts. Campaign planning must budget for that ratio.

## 11. Explainable AI (SHAP)

`src/explainability.py` + `scripts/generate_shap.py`:

- **Global:** `TreeExplainer` on the fitted RandomForest, mean |SHAP| over the
  test set → `reports/shap_report.md` + `shap_bar.png` / `shap_summary.png`.
  Top drivers: `IsMonthToMonth` (0.0679), `Contract` (0.0628),
  `TenureGroup` (0.0355), `InternetService_Fiber optic` (0.0347),
  `tenure` (0.0327), `OnlineSecurity_No` (0.0290), `TechSupport_No` (0.0231).
  These align with the EDA findings — a good consistency check.
- **Local:** per-customer signed contributions; e.g. DEMO001 (tenure=1,
  month-to-month, fiber, electronic check) gets probability 0.9043 with
  positive contributions from tenure, IsMonthToMonth, Contract, TenureGroup.
- **Cross-check:** permutation importance on the test set
  (`feature_importance_permutation.png`) — a model-agnostic method; agreement
  between the two increases confidence.
- **Fallback:** if SHAP is unavailable/too slow for a model, the code falls
  back to permutation importance automatically.

**Correlation vs feature importance vs causation:** correlation is symmetric
association between two variables; feature importance (SHAP/permutation)
describes how much *the fitted model* relies on a feature to make accurate
predictions; causation requires intervention (e.g. an A/B test). High SHAP
importance for `Contract` does not prove that forcing customers into two-year
contracts would stop churn — it says contract type is how *this model*
separates churners.

## 12. Customer risk scoring

```
probability = model.predict_proba(customer)[0, 1]
risk_score  = round(probability × 100)          # 0–100
category    = band lookup: LOW 0-29, MEDIUM 30-59, HIGH 60-79, CRITICAL 80-100
prediction  = "LIKELY_TO_CHURN" if probability ≥ 0.3826 else "NOT_LIKELY_TO_CHURN"
```

Bands are configurable in `src/config.py::RISK_BANDS`; the threshold is read
from `model_metadata.json` — nothing about predictions is hardcoded.
Business use: sort the customer base by score, apply the retention budget to
the CRITICAL/HIGH bands first, then evaluate campaign ROI per band to refine
the bands themselves.

## 13. Prediction architecture

`ChurnPredictor` (`src/prediction.py`):

1. Loads `models/churn_model.joblib` **once** (the file contains the full
   `imblearn.Pipeline`: ColumnTransformer → SMOTE(→) → estimator) and
   `model_metadata.json`.
2. Validates inputs (missing fields → `KeyError`; ranges → `ValueError`).
3. Runs the *identical* cleaning + feature engineering as training (verified
   by tests that train/infer paths share the same functions).
4. `predict_proba` → probability → risk score/category/label.
5. Optional `explain=True` attaches SHAP contributions.

The FastAPI layer (`app/`) adds Pydantic `Literal`/range validation (422 on
invalid input), loads the model at startup via the lifespan handler, and
exposes `/health`, `/predict`, `/predict-batch` with Swagger at `/docs`.
Verified live: health `{"status":"ok","model_name":"RandomForest"}`, single
prediction `0.9043 → score 90 → CRITICAL`, batch works, invalid payload → 422.

## 14. Testing methodology

`tests/` — **29 tests, all passing** (`python -m pytest tests/ -v`):

- **test_preprocessing.py (11):** dataset exists, shape/columns, target
  distribution (5174/1869), no duplicates, `TotalCharges` conversion (exactly
  11 zeros), target encoding, no nulls, no inconsistent categories,
  preprocessor fit/transform, unknown-category robustness, missing-column
  `KeyError`.
- **test_model.py (11):** risk-score mapping (0→0, 0.87→87, 1→100),
  out-of-range rejection, category bands, bounds of every prediction field,
  batch prediction, invalid input/value errors, probability ordering
  (risky > stable customer), metadata completeness, fresh-process reload
  round-trip.
- **test_api.py (7, via TestClient):** health, single, batch, missing field →
  422, bad category → 422, bad numeric → 422.

No test hardcodes a prediction; every assertion checks invariants
(probability ∈ [0,1], score ∈ [0,100], category ∈ allowed set) or relative
behaviour (risky customer scores higher than stable one).

## 15. Model limitations

1. Single-company historical snapshot — no guarantee for other populations.
2. Snapshot data: no temporal features or true event-time validation.
3. Operating point trades precision for recall: 46.9 % of flagged customers
   will not churn.
4. Available features are coarse (contract/billing); behavioural telemetry
   would raise the ceiling.
5. Threshold and bands are split-dependent; re-derive on retraining.
6. `HighMonthlyCharges` uses the input-data median — recomputed consistently
   per dataset, not stored as a fitted statistic (acceptable for a flag, but a
   production version should persist the fitted threshold).

## 16. Deployment considerations

- The artifact is a single Joblib file + JSON metadata → trivially portable;
  load once at process start, never train inside a request.
- API is stateless; horizontal scaling is safe (read-only model).
- Inputs are validated at the boundary (Pydantic) with explicit enums, so
  unseen categories cannot silently corrupt predictions.
- Version the model + metadata together; `model_metadata.json` records
  training date, features, metrics and threshold for auditability.

## 17. Monitoring and model drift

| Signal | Method | Trigger |
|---|---|---|
| Prediction drift | PSI on score distribution vs training baseline | PSI > 0.2 |
| Feature drift | PSI/KS per feature on incoming batch | any feature PSI > 0.2 |
| Performance drift | precision/recall/F1 on newly labelled outcomes | F1 drop > 10 % relative |
| Calibration | reliability diagram, Brier score monthly | Brier worsening |
| Segment health | metrics per contract/tenure segment | segment recall < 0.6 |

Log every prediction (features, probability, score, threshold, model version)
to enable delayed-label evaluation once churn outcomes are known.

## 18. Safe retraining strategy

1. **Schedule:** quarterly, or when a drift trigger fires.
2. **Data:** append new labelled period; keep the old window for stability
   comparison; never train on data already used for a reported test metric.
3. **Process:** re-run the identical pipeline (`scripts/train_and_report.py`)
   with the same seed and search space; compare PR-AUC/ROC-AUC on a frozen
   holdout that both old and new models are evaluated on.
4. **Gating:** promote only if the new model is better or equal on PR-AUC and
   no segment's recall degrades by > 5 points; otherwise keep the incumbent.
5. **Rollout:** shadow scoring for one week → canary (10 % traffic) → full;
   keep the previous artifact for instant rollback.
6. **Record:** new metadata row (date, data window, metrics, threshold,
   approver) in the model registry.

---

*All numbers in this document are generated by executing this repository's
code (`scripts/train_and_report.py`, `scripts/generate_shap.py`,
`python -m pytest tests/ -v`) on the IBM Telco dataset.*
