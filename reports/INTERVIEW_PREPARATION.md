# Interview Preparation Package — Customer Churn Prediction System

Everything below is grounded in the **actual implementation and executed
results** in this repository. Numbers cited here match
`reports/evaluation_report.md` and `reports/shap_report.md`.

---

## PART 1 — Two-minute project introduction (script)

> "I built an end-to-end churn prediction and risk analysis system on the IBM
> Telco dataset — 7,043 customers with a 26.5 % churn rate.
>
> The pipeline is fully reproducible: deterministic cleaning (I fixed the 11
> blank `TotalCharges` rows — they're tenure-0 customers, so they become 0.0),
> seven business-justified engineered features, and a leakage-safe
> `ColumnTransformer` inside an `imblearn.Pipeline`, so preprocessing and SMOTE
> can only ever see training folds.
>
> I compared four algorithms — Logistic Regression, Decision Tree, Random
> Forest and a calibrated SVM — with 5-fold stratified RandomizedSearchCV.
> Selection was by PR-AUC, not accuracy, because accuracy is misleading at
> 26.5 % minority rate. Random Forest won with ROC-AUC 0.848 and PR-AUC 0.651
> on a held-out test set of 1,057 customers.
>
> The operating threshold, 0.3826, was chosen by maximising F1.5 on the
> validation set only — recall-weighted, because missing a churner costs more
> than contacting a loyal customer. At that threshold the model catches 88 % of
> actual churners (recall 0.882, confusion matrix FN=33, TP=247).
>
> For explainability I used SHAP — global drivers are month-to-month
> contract, contract type and tenure group, which agree with my EDA findings —
> plus permutation importance as a model-agnostic cross-check.
>
> The output isn't just a label: every customer gets a churn probability, a
> 0–100 risk score and a LOW/MEDIUM/HIGH/CRITICAL category, served through a
> Python interface and a FastAPI service with Pydantic validation, all covered
> by 29 passing pytest tests."

---

## PART 2 — Concept-by-concept answers (with file references)

### 1. Problem statement
Retaining customers is cheaper than acquiring them. Build a system that
ranks customers by churn risk, quantifies that risk, and explains it — so a
retention team can spend a fixed budget where it matters most.

### 2. Dataset explanation
IBM Telco Customer Churn: 7,043 rows × 21 columns, one row per customer,
target `Churn` ∈ {Yes, No} → 1/0. Split: 5,174 No / 1,869 Yes = 26.54 % churn.
Features: demographics (gender, SeniorCitizen, Partner, Dependents), account
(tenure, Contract), services (InternetService + 6 add-ons, PhoneService,
MultipleLines), billing (PaymentMethod, PaperlessBilling, MonthlyCharges,
TotalCharges). Public, real, imbalanced — ideal for this assessment.
Limitation: single-company historical snapshot, no time dimension.

### 3. Data cleaning methodology (`src/data_cleaning.py`)
- `standardise_text` — strip whitespace from all string cells.
- `convert_total_charges` — `pd.to_numeric(errors="coerce")`; blanks → 0.0
  (all 11 blanks have `tenure == 0`: no bill posted yet — a deterministic,
  business-consistent rule, not a learned statistic, so no leakage). Raises on
  any other non-numeric value.
- `convert_binary_columns` — SeniorCitizen to int64.
- `encode_target` — Yes/No → 1/0; no-op when the target column is absent
  (inference records), so training and inference share one code path.
- Validation: `identify_blank_strings`, `identify_inconsistent_categories`
  (case/whitespace merges — result: none), `validate_numerical_ranges`.
- Raw CSV is never modified; cleaned output goes to `data/processed/`.

### 4. EDA findings (all computed, in `notebooks/customer_churn_eda.ipynb`)
1. Month-to-month churn 42.71 % vs one-year 11.27 % vs two-year 2.83 %.
2. Electronic check 45.29 % vs credit card 15.24 %.
3. Fiber optic 41.89 % vs DSL 18.96 % vs no internet 7.40 %.
4. Senior citizens 41.68 % vs 23.61 %.
5. No tech support 41.64 % vs with tech support 15.17 %.
6. Gender ≈ no effect (26.92 % vs 26.16 %).
7. No IQR outliers in the three numeric columns; no duplicates/nulls.
Concepts: leakage (fitting before splitting), multicollinearity
(tenure/TotalCharges/MonthlyCharges are mechanically related), imbalance
(26.5 %), outliers (none), limitations (snapshot data).

### 5. Feature engineering (`src/feature_engineering.py`)
Seven derived features: `TenureGroup` (ordered bins — captures step-like
churn/tenure relation for linear models), `AverageChargesPerMonth`
(TotalCharges/max(tenure,1) — tenure-normalised spend), `NumberOfAdditionalServices`
(6 add-ons), `CustomerServiceAdoptionCount` (4 support services — switching-cost
proxy), `HasInternetService`, `IsMonthToMonth` (strongest behavioural flag),
`HighMonthlyCharges` (≥ input median). `customerID` dropped — a unique key
cannot generalise. No target-derived features.

### 6. Encoding methods
- One-hot (14 nominal columns → 38 columns) — no invented order;
  `handle_unknown="ignore"` for inference robustness.
- Ordinal — only where a genuine order exists: `Contract`
  (Month-to-month < One year < Two year) and `TenureGroup`
  (0-12 < 13-24 < 25-48 < 49-72 < 72+).
- Binary 0/1 columns pass through unchanged.
- Label encoding rejected for nominal variables: it imposes a fake numeric
  order on tree-distance and linear models alike.

### 7. Scaling techniques
`StandardScaler` (zero mean, unit variance) for Logistic Regression and SVM —
their objectives depend on Euclidean distances and L2 regularisation; without
scaling `TotalCharges` (0–8,684) would dwarf `tenure` (0–72). Tree models get
**no** scaling: splits are threshold-based and scale-invariant, so scaling
would only add cost. Standardisation preferred over min-max because it is less
distorted by the (admittedly few) extreme values.

### 8. Train/validation/test split (`src/train.py::make_split`)
Stratified 70/15/15 → 4,929 / 1,057 / 1,057 with churn rate ≈ 0.265 in all
three (stratify=y preserves class ratios). Two-stage split: first hold out the
test set, then carve validation from the remainder. Roles: **train** fits
everything; **validation** selects the threshold; **test** is touched exactly
once, for the final report. All fitting (scaler, encoders, SMOTE, model) happens
inside the pipeline on training folds only.

### 9. Logistic Regression
Linear model: log-odds = weighted sum of features; sigmoid maps to
probability. Regularised with L2 (C controls strength; C=1.0 won). Used as the
**baseline**: fast, calibrated, fully interpretable (coefficients = log-odds
change per unit). Weakness: cannot capture non-linear interactions (e.g.
tenure × contract) unless explicitly engineered. Result: PR-AUC 0.631.

### 10. Decision Tree
Greedy recursive partitioning on Gini impurity. Interpretable, needs no
scaling, captures non-linearity. Overfits by default → tuned
`max_depth=8, min_samples_leaf=8, min_samples_split=2` (regularisation:
deeper trees and tiny leaves memorise noise). Result: highest accuracy at 0.5
threshold (0.774) but lowest PR-AUC (0.585) — single trees have high variance.

### 11. Random Forest
Bagging of ~100 decorrelated trees (bootstrap samples + random feature
subsets), averaged — variance reduction via ensembling. Tuned:
`n_estimators=100, max_depth=8, min_samples_leaf=4, min_samples_split=2`,
`class_weight="balanced"`. Robust to noise, handles non-linearity and
interactions natively, scales features automatically (no scaling needed).
Winner: PR-AUC 0.651, ROC-AUC 0.848. Cost: less interpretable than a single
tree → addressed with SHAP.

### 12. SVM
Max-margin classifier; RBF kernel for non-linearity (grid included both
kernels; **linear, C=0.1 won** — the scaled feature space is already
near-linearly separable and heavy regularisation generalises better).
Imbalance handled by `class_weight="balanced"`. Probabilities: instead of
`SVC(probability=True)` (internal 5-fold CV — measured too slow), I wrap
`SVC` in `CalibratedClassifierCV(cv=3, method="sigmoid")` — satisfies the
calibration requirement, ~10× faster. Note: SVM probabilities are compressed
below 0.5 at default threshold (0 precision at 0.5) but its ranking is strong
(ROC-AUC 0.842); its own validation threshold 0.4715 restores
recall 0.764 / F1 0.629.

### 13. TensorFlow/Keras — why NOT used
Not included, deliberately: 50 features and 4,929 training rows are tabular
data where a feed-forward net adds parameters, not signal; published Telco
benchmarks show MLPs at or below tuned Random Forest performance, with worse
interpretability and reproducibility. The assessment says "if justified" — it
isn't justified here, and I can defend that with the dataset's size.

### 14. Hyperparameter tuning
`RandomizedSearchCV` (not exhaustive GridSearch — better coverage per CPU
minute) with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`,
scoring = `average_precision` (PR-AUC, right metric for imbalance), `refit=True`.
Search spaces per model (see README §8). Random state 42 everywhere →
reproducible. Test set never touched during search.

### 15. Class imbalance handling
(1) Stratified splits keep 26.5 % everywhere; (2) SMOTE inside the training
pipeline for LR/DT (`imblearn.Pipeline` guarantees CV clones resample within
folds only — never validation/test); (3) `class_weight="balanced"` for RF and
SVM (reweights loss); (4) evaluation emphasises PR-AUC/F1/recall — a
"always no-churn" model would score 73.5 % accuracy while catching nobody.

### 16. Evaluation metrics
Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix,
classification report — all in `src/evaluate.py`. Final test numbers (RF @
0.3826): accuracy 0.7039, precision 0.4687, **recall 0.8821**, F1 0.6121,
ROC-AUC 0.8476, PR-AUC 0.6507, TN=497 FP=280 FN=33 TP=247.
- TP = churner flagged (offer well aimed); FN = churner missed (lost revenue);
  FP = loyal customer contacted (wasted budget); TN = correct no-action.
- Accuracy misleading: majority class alone = 73.5 %.
- Recall matters: a missed churner is unrecoverable.
- Precision matters: each FP costs a retention offer.
- F1 balances them; F1.5 tilts to recall for churn.
- ROC-AUC = ranking quality across thresholds (class-agnostic); PR-AUC =
  quality on the minority class, stricter under imbalance → drives selection.

### 17. Model selection reasoning
Selection criterion: **highest PR-AUC** (threshold-independent) — RandomForest
0.651 > SVM 0.632 > LR 0.631 > DT 0.585, corroborated by ROC-AUC (0.848
highest). Honest caveat I can defend: SVM's F1 at its own threshold (0.629) is
marginally above RF's (0.612) — but the gap is within split noise, SVM ranks
worse overall, and RF has the highest recall (0.882), which is the business
priority. Never selected on accuracy alone (DecisionTree had the highest
accuracy at 0.5 and was rejected).

### 18. Threshold selection (`src/train.py::select_threshold`)
Per model, on the **validation set only**: sweep all candidate thresholds from
`precision_recall_curve`, compute F-beta with β=1.5 (recall weighted
1.5² = 2.25× precision), take the arg-max. RF → 0.3826. Business trade-off:
below 0.3826 we catch a few more churners but the campaign wastes offers on
loyal customers; above it we start missing churners whose retention value
exceeds the wasted offers. Threshold persisted in metadata, applied at
inference — configurable, never hardcoded.

### 19. SHAP explanation
`TreeExplainer` on the fitted RF; global mean |SHAP| on the test set. Top
drivers: IsMonthToMonth (0.0679), Contract (0.0628), TenureGroup (0.0355),
InternetService_Fiber optic (0.0347), tenure (0.0327), OnlineSecurity_No
(0.0290), TechSupport_No (0.0231). Local explanations give per-feature signed
contributions (positive → toward churn). Cross-checked with permutation
importance (drop in test ROC-AUC when a feature is shuffled). SHAP explains
the *model*, not causation: high importance for Contract ≠ proof that forcing
two-year contracts stops churn — that needs an A/B test. Correlation is
symmetric association; importance is model reliance; causation requires
intervention.

### 20. Risk scoring methodology (`src/risk_scoring.py`)
`risk_score = round(probability × 100)`; category via configurable bands
(LOW 0–29, MEDIUM 30–59, HIGH 60–79, CRITICAL 80–100) in
`config.RISK_BANDS`; prediction label = probability ≥ 0.3826 →
LIKELY_TO_CHURN. Bands are presentational only — they never alter model
output. Business use: sort base by score, fund retention top-down until budget
exhausts, then measure ROI per band to retune bands.

### 21. Prediction workflow
`ChurnPredictor.predict()`: validate fields (KeyError on missing, ValueError
on out-of-range) → identical cleaning + feature engineering as training →
pipeline `predict_proba` (ColumnTransformer applies the fitted encoders/scaler)
→ probability → risk score/category/label → optional SHAP explanation.
Customer ID is a label only, never a feature. Demo output: DEMO001
(tenure 1, month-to-month, fiber, electronic check) → 0.9043 → score 90 →
CRITICAL; DEMO002 (tenure 60, two-year, DSL, auto-pay) → 0.0841 → 8 → LOW.

### 22. Model serialization (`src/train.py::save_model`)
`joblib.dump` of the **entire imblearn.Pipeline** (ColumnTransformer + SMOTE +
estimator) → `models/churn_model.joblib` (3.4 MB), so a fresh process loads
preprocessing and model together — training and inference transformations are
identical by construction. `models/model_metadata.json` records model name,
version, dataset, training date, feature names, full metrics, selected
threshold, random state. Verified: `tests/test_model.py::test_model_reloads_roundtrip`
loads in a fresh predictor and predicts.

### 23. Model limitations
Snapshot data from one company (no temporal validation, no behavioural
telemetry); operating point sacrifices precision (46.9 % of flagged customers
won't churn); threshold/bands are split-dependent; coarse feature set;
`HighMonthlyCharges` recomputed from input median rather than a persisted
fitted statistic; absolute performance (PR-AUC 0.65) reflects the feature
ceiling, not model failure.

### 24. Future improvements
Temporal splits + drift monitoring (PSI on scores/features), richer signals
(support tickets, usage), isotonic calibration with reliability diagrams,
cost-sensitive thresholding via an explicit campaign-ROI model, model registry
with shadow→canary→full rollout (see TECHNICAL_DOCUMENTATION §18).

---

## PART 3 — 30+ likely interviewer questions with correct answers

**Q1. Why did you choose this dataset?**
Public, real, well-known (easy for the interviewer to verify), 7,043 rows with
genuine quality issues (blank TotalCharges) and a natural 26.5 % imbalance —
it exercises cleaning, imbalance handling and honest evaluation.

**Q2. What data-quality issues did you find?**
11 blank strings in TotalCharges (all tenure=0 customers), zero nulls,
zero duplicates, zero inconsistent categories, zero IQR outliers.

**Q3. Why convert blanks to 0 instead of dropping/imputing?**
Those rows are customers with tenure 0 — no bill has been posted, so 0.0 is
the true value, not an estimate. A mean/median imputation would invent data;
dropping would discard real new customers. It's a deterministic rule → no
leakage.

**Q4. What is data leakage and how did you prevent it?**
Leakage = information from outside the training set influencing the model.
Prevented by: splitting first; fitting scaler/encoders/SMOTE only on training
folds (pipeline + CV clones); validation only for threshold, test only for the
final report; deterministic cleaning; no target-derived features; dropping
customerID.

**Q5. Why stratified splitting?**
The 26.5 % churn rate must hold in every partition, otherwise a fold with 15 %
churn distorts threshold selection and metric variance. `stratify=y` guarantees
the ratio.

**Q6. Why 70/15/15 rather than 80/20?**
A separate validation set is required because the test set must stay untouched
during threshold selection; 1,057 test rows give ±3 pt metric stability while
4,929 training rows are enough for these model families.

**Q7. Why SMOTE only in training?**
Resampling test/validation would fabricate data the model is scored on —
inflating metrics (leakage). `imblearn.Pipeline` applies SMOTE inside each CV
fold after splitting, so synthetic points never cross partitions.

**Q8. Why not just use class weights everywhere?**
Weights are used where appropriate (RF, SVM). SMOTE is used for LR/DT to give
the linear/boundary models real minority examples. Both were applied
consistently and documented; neither touches evaluation data.

**Q9. Why StandardScaler and not MinMax?**
Standardisation keeps the Gaussian-ish assumption of the logistic/SVM
objectives and is robust to the few large TotalCharges values; MinMax would
squash everything into [0,1] dominated by outliers and require re-fitting at
inference if new extremes appear.

**Q10. Why one-hot instead of label encoding?**
Label encoding imposes a numeric order on nominal variables (e.g. payment
methods) which linear models would treat as ordinal magnitude and trees would
split on arbitrarily. One-hot removes the false order; ordinal encoding is used
only for Contract/TenureGroup where the order is real.

**Q11. How many features does the model see?**
50 after transformation: 6 scaled numeric + 4 binary + 2 ordinal + 38 one-hot
(from 14 nominal columns). From 26 raw post-engineering columns.

**Q12. Explain Logistic Regression like I'm five.**
It draws the best straight-line boundary (in weighted feature space) between
churners and stayers, converts the distance to a probability with a sigmoid,
and L2 regularisation (C) keeps the weights small so it doesn't overfit. It's
my baseline: interpretable coefficients, calibrated probabilities, but linear.

**Q13. How does a Decision Tree decide splits?**
Greedily pick the feature/threshold that most reduces class impurity (Gini):
Σ p(1-p). Depth 8 + min_samples_leaf 8 were tuned to stop it memorising noise
— an untuned tree reaches ~100 % train accuracy and ~0.58 PR-AUC here.

**Q14. Why did Random Forest beat a single tree?**
Averaging 100 decorrelated trees (bootstrap + random feature subsets) cancels
individual-tree variance while keeping non-linear capacity. Result: PR-AUC
0.585 (tree) → 0.651 (forest).

**Q15. Why is SVM's accuracy-at-0.5 so bad but its AUC fine?**
Its sigmoid-calibrated probabilities rarely exceed 0.5 (the calibration maps
margins conservatively), so threshold 0.5 predicts almost no churners → 0
precision/recall. Its *ranking* is excellent (ROC-AUC 0.842); giving it its
validation-selected threshold 0.4715 yields recall 0.764, F1 0.629. This is
exactly why thresholds are chosen per model on validation data.

**Q16. What does C mean in SVM/LR?**
Regularisation strength: small C = wider margin, more tolerance for misclassif
ied points (better generalisation); large C = penalises every error hard
(narrow margin, overfit). Grid: 0.1–100 for LR, 0.1–10 for SVM.

**Q17. Why RandomizedSearchCV over GridSearchCV?**
The grids are multi-dimensional (RF: 3×4×3×3 = 108 combos); random search
samples the space efficiently — studies show random search finds near-optimal
regions faster than grid when some hyperparameters matter more than others.

**Q18. Why scoring=average_precision in the search?**
Because accuracy-based tuning would happily optimise a model that ignores the
minority class. PR-AUC measures quality on churners specifically, which is the
business target.

**Q19. What does cross-validation add here?**
5-fold stratified CV makes the tuning score an average over 5 different
train/validation slices → less sensitive to one lucky split → more robust
hyperparameters. The final test set remains the only unbiased estimate.

**Q20. Why did you select by PR-AUC, not accuracy?**
DecisionTree had the highest accuracy (0.774 at 0.5) yet the worst PR-AUC
(0.585) — accuracy rewards predicting the 73.5 % majority. PR-AUC is
threshold-independent and focuses on the minority class; RF led it (0.651)
while also leading ROC-AUC.

**Q21. Why F1.5 for threshold selection?**
F-beta with β>1 weights recall β² times precision. For churn, a missed
churner (lost lifetime value) costs more than an unnecessary offer (bounded
cost). β=1.5 → recall weighted 2.25× precision. The chosen threshold 0.3826
delivers recall 0.882 at precision 0.469.

**Q22. Isn't 46.9 % precision wasteful?**
It means 280 of 527 flagged customers wouldn't have churned. Whether that's
acceptable depends on offer cost vs churner value — which is why the threshold
is a configurable business parameter, and future work plugs in an explicit ROI
function. The current setting favours not losing customers.

**Q23. Explain the confusion matrix numbers.**
Test set: 280 actual churners → 247 caught (TP), 33 missed (FN); 777 actual
loyal → 497 correctly ignored (TN), 280 contacted anyway (FP). Recall =
247/280 = 0.882; precision = 247/527 = 0.469.

**Q24. ROC-AUC vs PR-AUC?**
ROC-AUC = P(model ranks a random churner above a random non-churner) —
insensitive to class ratio. PR-AUC = area under precision-recall —
focuses on the positive class and penalises false positives harder; more
informative at 26.5 % minority. Both reported; PR-AUC drives selection.

**Q25. What is SHAP and how does it work?**
SHAP assigns each feature a contribution to the difference between the
prediction and the expected (baseline) output, satisfying local-accuracy,
missingness and consistency axioms (cooperative-game Shapley values). For
trees, TreeExplainer computes exact values fast. Global importance = mean
|SHAP| across the test set.

**Q26. Is SHAP feature importance causation?**
No. SHAP explains the model's behaviour, not the world. Correlation = symmetric
association; importance = model reliance; causation requires intervention
(A/B test). Example: fiber customers churn more — could be price, service
quality, or demographics; SHAP can't distinguish.

**Q27. Why is gender in the model if it has no effect?**
EDA shows 26.9 % vs 26.2 % — near zero. It's kept as a raw column because
removing features based on EDA of the full dataset would be a mild form of
peeking; the model itself assigns it near-zero SHAP importance, so it costs
nothing. (Also a fairness consideration: protected attributes are often
retained for bias auditing rather than silently dropped.)

**Q28. How does the risk score differ from probability?**
Probability ∈ [0,1] from the model; score = probability × 100 rounded — a
presentation transform; category = configurable band lookup. None of them
change the model; bands live in config.RISK_BANDS and the threshold in
model_metadata.json.

**Q29. Could you deploy this as-is?**
The core is deployable: single Joblib artifact, stateless FastAPI, Pydantic
input validation, model loaded at startup, tests. Production gaps I'd close:
prediction logging, drift monitors, model registry, shadow/canary rollout,
and a delayed-label evaluation loop (documented in TECHNICAL_DOCUMENTATION
§16–18).

**Q30. How do you know the model will work on new customers?**
I don't know for certain — I measured it on 1,057 untouched rows (ROC-AUC
0.848, recall 0.882 at the chosen threshold) with a fixed seed so it's
reproducible, and I state the limits: same-company snapshot, no temporal
validation, feature ceiling. Generalisation claims beyond that would be
dishonest.

**Q31. What would you do differently with more time?**
Time-based validation on real longitudinal data; behavioural features
(app usage, support tickets); isotonic calibration + reliability diagrams;
cost-sensitive thresholding from campaign ROI; drift monitoring with PSI
triggers; probability calibration comparison across models.

**Q32. Why is customerID not a feature?**
It's a unique key per row — zero generalisation value, and letting it in
encourages models to memorise row identity (pure leakage). It's dropped in
`engineer_features` and only used as an output label.

**Q33. What breaks if I add a new category to a column at inference?**
`OneHotEncoder(handle_unknown="ignore")` maps unseen categories to all-zero
one-hot columns — prediction still works (degraded gracefully), and Pydantic
enums at the API boundary reject invalid values with 422 before they reach
the model. Tested in `test_preprocessor_handles_unknown_category`.

**Q34. How reproducible is this?**
`RANDOM_STATE = 42` for split/search/SMOTE/RF, pinned versions in
requirements.txt (numpy 1.26.4, pandas 2.2.3, sklearn 1.10, shap 0.46 — a
combination I had to resolve deliberately after version conflicts), shuffled
stratified CV. Re-running `scripts/train_and_report.py` reproduces the tables.

**Q35. Why did you pin pandas 2.2.3 instead of 3.x?**
pandas 3.0 broke Seaborn 0.13's boxplot (`SeriesGroupBy.grouper` removed) and
pulled NumPy 2.x, which broke Matplotlib 3.8's compiled extensions. I
downgraded to the stable, mutually-compatible set rather than papering over
import errors — dependency conflicts are part of engineering, and the pins are
documented in requirements.txt with the rationale.

**Q36. Walk me through `train.py`'s main loop.**
`run_full_pipeline`: (1) load + clean + engineer; (2) stratified
train/val/test split; (3) for each of 4 models, `RandomizedSearchCV` with 5
stratified folds on the train split, refit on train; (4) evaluate every model
on test at 0.5; (5) select each model's threshold by F1.5 on validation;
(6) re-evaluate test at those thresholds; (7) pick best by PR-AUC; (8)
`save_model` (Joblib + metadata) and write comparison CSVs. Test data is
read only in steps 4–6, never for fitting or selection of hyperparameters.

---

## PART 4 — Source-file walkthroughs (defend these)

### `src/config.py`
Single source of truth: `RANDOM_STATE = 42`, all paths derived from
`PROJECT_ROOT = Path(__file__).resolve().parents[1]` (robust to launch
directory), schema lists (`NUMERIC_COLUMNS`, `NOMINAL_CATEGORICAL_COLUMNS`,
`ORDINAL_CATEGORICAL_COLUMNS`, `EXPECTED_COLUMNS`), `CONTRACT_ORDER`,
`RISK_BANDS`, `DEFAULT_THRESHOLD`. Why: no magic values elsewhere; one place
to change bands/paths/seeds.

### `src/preprocessing.py::build_preprocessor`
Builds five transformer branches — numeric (scaler or passthrough),
binary (passthrough), contract (OrdinalEncoder with explicit categories,
`handle_unknown="use_encoded_value", unknown_value=-1`), tenure_group (same),
nominal (OneHotEncoder `handle_unknown="ignore", sparse_output=False`) —
composed by `ColumnTransformer(remainder="drop")`. Unfitted on purpose: the
pipeline fits it on training data only. `with_scaling=False` variant serves
tree models. `get_feature_names_out()` gives the 50 final names used by SHAP
and reports.

### `src/train.py::select_threshold`
```python
y_proba = model.predict_proba(X_val)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_val, y_proba)
f_beta = (1+β²)·P·R / (β²·P + R)          # β = 1.5
best = thresholds[argmax(f_beta)]          # guarded for array-length edge
```
Defensible points: validation-only input; vectorised (no loop over
thresholds); `nan_to_num` guards division-by-zero at degenerate endpoints;
edge guard when argmax lands beyond the thresholds array.

### `src/risk_scoring.py`
`probability_to_risk_score` validates range and rounds; `risk_category_for_score`
walks configurable bands and raises if none match (no silent fallthrough);
`score_prediction` returns a frozen `RiskResult` dataclass → JSON-ready via
`asdict`. Pure functions → unit-testable without a model.

### `src/prediction.py::_prepare_features`
Replicates the training path exactly: `clean_dataframe` → `engineer_features`
→ `assert_feature_alignment` (raises KeyError naming missing columns — schema
drift guard). Note the two inference-tolerance decisions: `encode_target`
no-ops when Churn is absent, `engineer_features` drops customerID with
`errors="ignore"`. Both were found *by the test suite* — evidence the tests
work.

### `app/main.py`
Lifespan handler loads the model once at startup (never per-request, never
trains). Endpoints: `/health` (model name/version from metadata),
`/predict`, `/predict-batch` with Pydantic `Literal` enums + Field ranges →
422 on invalid input before any model code runs. Service layer pops
`customer_id` so it can never leak into features.

### `tests/test_model.py::test_probabilities_vary_with_features`
Guards against a degenerate model: a month-to-month fiber/e-check customer
must score higher than a two-year DSL auto-pay customer. Relative assertion —
no hardcoded probabilities — so it stays valid across retrains.

---

*Numbers verified against `reports/evaluation_report.md` (generated by
`scripts/train_and_report.py`) and `reports/shap_report.md`. Run
`python -m pytest tests/ -v` → 29 passed before any interview.*
