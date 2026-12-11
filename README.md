# Customer Churn Prediction and Risk Analysis System

An end-to-end, production-style machine-learning application that predicts
customer churn probability, assigns a 0–100 risk score with a risk category,
and explains every prediction with SHAP — built on the public **IBM Telco
Customer Churn** dataset.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.10-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen)

---

## 1. Problem statement

Customer churn — when a customer stops doing business with a company — is one
of the most expensive problems in subscription businesses. Acquiring a new
customer costs significantly more than retaining an existing one. The goal of
this project is to build a reliable system that:

1. Analyses historical customer information.
2. Learns the patterns associated with churn.
3. Outputs a calibrated churn **probability**, a **risk score** (0–100) and a
   **risk category** (LOW / MEDIUM / HIGH / CRITICAL) for every customer.
4. Explains *why* each prediction was made (Explainable AI).
5. Serves predictions through a reusable Python interface **and** a REST API.

## 2. Key features

- **Reproducible pipeline** — fixed random seed (42), pinned dependency
  versions, deterministic cleaning.
- **Leakage-safe preprocessing** — a scikit-learn `ColumnTransformer` inside an
  `imblearn.Pipeline`, fitted only on training data; SMOTE applied only inside
  the training pipeline.
- **Four algorithms compared** — Logistic Regression, Decision Tree, Random
  Forest, SVM (with probability calibration), all hyperparameter-tuned with
  stratified cross-validation.
- **Validation-selected operating threshold** — F1.5 optimised on the
  validation set (recall-weighted for the churn business case).
- **Explainability** — global and per-customer SHAP values, plus permutation
  importance as a model-agnostic cross-check.
- **Risk scoring engine** — configurable probability → score → category bands.
- **REST API** — FastAPI with Pydantic validation, Swagger docs at `/docs`.
- **Automated tests** — 29 pytest tests covering data, preprocessing, model,
  risk scoring, persistence and API endpoints.

## 3. Technology stack

| Layer | Technologies |
|---|---|
| Language | Python 3.12 |
| Data | NumPy 1.26, Pandas 2.2 |
| Visualisation | Matplotlib 3.8, Seaborn 0.13 |
| ML | scikit-learn 1.10, imbalanced-learn 0.14, Joblib |
| Explainability | SHAP 0.46 |
| API | FastAPI 0.115, Pydantic 2.9, Uvicorn |
| Testing | Pytest 9 |
| Notebooks | Jupyter Notebook |

## 4. Dataset

- **Name:** IBM Telco Customer Churn
- **Preferred source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Mirror used by the automated downloader:**
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Size:** 7,043 customers × 21 columns
- **Target:** `Churn` (Yes = 1, No = 0) — **26.54 % churners** (1,869 / 7,043)

> **Disclosure:** this is a *historical sample dataset* published by IBM. Its
> patterns do **not** guarantee performance on another company's customers.

### Column descriptions

| Column | Type | Description |
|---|---|---|
| customerID | string | Unique customer identifier (**not** used as a model feature) |
| gender | categorical | Female / Male |
| SeniorCitizen | binary | 1 = senior citizen, 0 = otherwise |
| Partner | categorical | Has a partner (Yes/No) |
| Dependents | categorical | Has dependents (Yes/No) |
| tenure | numeric | Months with the company (0–72) |
| PhoneService | categorical | Has phone service (Yes/No) |
| MultipleLines | categorical | Yes / No / No phone service |
| InternetService | categorical | DSL / Fiber optic / No |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | categorical | Add-on services (Yes / No / No internet service) |
| Contract | ordinal | Month-to-month / One year / Two year |
| PaperlessBilling | categorical | Yes / No |
| PaymentMethod | categorical | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| MonthlyCharges | numeric | Monthly bill ($) |
| TotalCharges | numeric | Total bill to date ($) — **contains 11 blank strings** |
| Churn | target | Yes / No |

### Dataset acquisition

```bash
# Option 1 — automated download (no credentials required)
python -c "from src import data_loader; data_loader.download_dataset()"

# Option 2 — Kaggle API (requires ~/.kaggle/kaggle.json)
python -c "from src import data_loader; data_loader.download_dataset(prefer_kaggle=True)"

# Option 3 — manual: download from the Kaggle link and save as
#            data/raw/Telco-Customer-Churn.csv
```

The loader validates shape, required columns and target values, and raises
`DataUnavailableError` / `DataValidationError` with actionable messages. The raw
file is never modified.

### Key EDA findings (computed in `notebooks/customer_churn_eda.ipynb`)

1. **Month-to-month contracts dominate churn** — 42.71 % churn vs 11.27 %
   (one-year) and 2.83 % (two-year).
2. **Electronic-check payers churn most** — 45.29 % vs 15.24 % (credit card).
3. **Fiber-optic customers churn far more** — 41.89 % vs 18.96 % (DSL) and
   7.40 % (no internet).
4. **Senior citizens churn at ~1.8× the rate** — 41.68 % vs 23.61 %.
5. **Lack of tech support predicts churn** — 41.64 % without vs 15.17 % with.
6. **Gender has no meaningful effect** — 26.92 % vs 26.16 %.
7. **No IQR outliers, no duplicates, no nulls** after cleaning; 11 blank
   `TotalCharges` rows (all tenure = 0).

## 5. Project architecture

```
customer-churn-prediction/
├── data/
│   ├── raw/                  # original CSV (never modified) + acquisition docs
│   └── processed/            # cleaned + feature-engineered CSVs (generated)
├── notebooks/
│   └── customer_churn_eda.ipynb   # EDA, executes end-to-end
├── src/
│   ├── config.py             # paths, seeds, schema, risk bands
│   ├── data_loader.py        # acquisition + validation
│   ├── data_cleaning.py      # deterministic cleaning
│   ├── feature_engineering.py# derived features (business-justified)
│   ├── preprocessing.py      # ColumnTransformer (no leakage)
│   ├── eda.py                # EDA suite + figures
│   ├── train.py              # split, tuning, threshold, persistence
│   ├── evaluate.py           # metrics, comparison tables, plots
│   ├── explainability.py     # SHAP + permutation importance
│   ├── risk_scoring.py       # probability → score → category
│   └── prediction.py         # reusable inference interface
├── app/                      # FastAPI service (main, schemas, services)
├── scripts/                  # runnable entry points (train, shap, demos)
├── tests/                    # 29 pytest tests
├── models/                   # churn_model.joblib + model_metadata.json
├── reports/                  # evaluation report, SHAP report, technical docs
├── examples/                 # sample API request payloads
├── app.py                    # uvicorn entry point
├── requirements.txt
└── README.md
```

### Design decisions

- **Cleaning separated from loading** — the raw CSV stays byte-identical;
  every transformation lives in an auditable function.
- **`ColumnTransformer` inside `imblearn.Pipeline`** — preprocessing, SMOTE and
  the estimator fit together, so the *same* transformations run at training and
  inference, and SMOTE can never touch validation/test data.
- **Two preprocessors** — scaled for Logistic Regression/SVM, unscaled for
  tree models (trees are scale-invariant; scaling would only add cost).

## 6. Installation

```bash
git clone <your-repo-url> customer-churn-prediction
cd customer-churn-prediction

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Environment note:** `requirements.txt` pins the exact versions verified in
> this project. In particular `numpy==1.26.4` + `pandas==2.2.3` +
> `shap==0.46.0` are a *tested-compatible* combination — newer NumPy 2.x
> breaks Matplotlib 3.8 and SHAP 0.46, and pandas 3.0 breaks Seaborn 0.13.

## 7. Usage

### 7.1 Exploratory data analysis

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/customer_churn_eda.ipynb
```

Figures are written to `reports/figures/`.

### 7.2 Train the models

```bash
python scripts/train_and_report.py
```

This runs the full pipeline: cleaning → feature engineering → stratified
train/validation/test split → tuning of 4 models → test evaluation →
threshold selection → model persistence → comparison tables, figures and
`reports/evaluation_report.md`. Runtime ≈ 3 minutes.

### 7.3 Generate explainability artefacts

```bash
python scripts/generate_shap.py
```

Writes `reports/figures/shap_summary.png`, `shap_bar.png` and
`reports/shap_report.md`.

### 7.4 Predict

```bash
# Single customer + batch + SHAP explanation
python scripts/predict_demo.py
```

Python API:

```python
from src.prediction import ChurnPredictor

predictor = ChurnPredictor()          # loads models/churn_model.joblib
result = predictor.predict(
    {"gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", ...},
    customer_id="DEMO001",
)
# {'customer_id': 'DEMO001', 'churn_probability': 0.9043,
#  'risk_score': 90, 'risk_category': 'CRITICAL',
#  'prediction': 'LIKELY_TO_CHURN', 'threshold': 0.3826}
```

### 7.5 Run the API

```bash
python app.py           # or: uvicorn app.main:app --reload
```

- Health: `GET http://127.0.0.1:8000/health`
- Predict: `POST /predict` — payload in `examples/predict_request.json`
- Batch: `POST /predict-batch` — payload in `examples/batch_request.json`
- Swagger UI: `http://127.0.0.1:8000/docs`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json
```

### 7.6 Tests

```bash
python -m pytest tests/ -v
```

**Result: 29 passed** (data loading, cleaning, preprocessing, risk scoring,
model loading, single/batch prediction, invalid inputs, persistence, API
endpoints).

## 8. Actual model evaluation results

*(All numbers below are real outputs of `scripts/train_and_report.py` on the
held-out test set — 1,057 customers, never seen during training or tuning.)*

### Data split (stratified)

| Partition | Rows | Churn rate |
|---|---|---|
| Train | 4,929 | 0.265 |
| Validation | 1,057 | 0.266 |
| Test | 1,057 | 0.265 |

### Comparison at the default threshold (0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **RandomForest** | 0.7597 | 0.5305 | 0.8071 | 0.6402 | **0.8476** | **0.6507** |
| SVM | 0.7351 | 0.0000 | 0.0000 | 0.0000 | 0.8423 | 0.6320 |
| LogisticRegression | 0.7370 | 0.5023 | 0.7964 | 0.6160 | 0.8447 | 0.6314 |
| DecisionTree | 0.7739 | 0.5608 | 0.6750 | 0.6126 | 0.8137 | 0.5846 |

> SVM shows 0 precision/recall at 0.5 because its sigmoid-calibrated
> probabilities rarely cross 0.5 — its *ranking* is still good (ROC-AUC 0.8423).
> This is exactly why each model gets a validation-selected threshold below.

### Comparison at each model's validation-selected threshold

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **RandomForest** | **0.3826** | 0.7039 | 0.4687 | **0.8821** | 0.6121 | **0.8476** | **0.6507** |
| SVM | 0.4715 | 0.7616 | 0.5350 | 0.7643 | 0.6294 | 0.8423 | 0.6320 |
| LogisticRegression | 0.4404 | 0.7200 | 0.4837 | 0.8464 | 0.6156 | 0.8447 | 0.6314 |
| DecisionTree | 0.2331 | 0.6689 | 0.4368 | 0.8643 | 0.5803 | 0.8137 | 0.5846 |

### Best model: RandomForest

- **Selection criterion:** highest PR-AUC (threshold-independent ranking
  quality — the right criterion under class imbalance, where accuracy would
  favour a trivial majority-class predictor).
- **Operating threshold:** `0.3826`, chosen by maximising **F1.5** on the
  *validation* set (recall weighted above precision — missing an actual
  churner is costlier than contacting a customer who would have stayed).
- **Final test metrics:** accuracy 0.7039, precision 0.4687, **recall 0.8821**,
  F1 0.6121, ROC-AUC 0.8476, PR-AUC 0.6507.
- **Confusion matrix:** TN = 497, FP = 280, FN = 33, TP = 247.
  Only **33 of 280 churners were missed**; the cost is 280 retention contacts
  to customers who would have stayed.

### Best hyperparameters (after 5-fold stratified RandomizedSearchCV)

| Model | Best parameters |
|---|---|
| LogisticRegression | C=1.0, class_weight=None |
| DecisionTree | max_depth=8, min_samples_leaf=8, min_samples_split=2 |
| RandomForest | n_estimators=100, max_depth=8, min_samples_leaf=4, min_samples_split=2 |
| SVM | linear kernel, C=0.1, gamma=scale (SVC wrapped in CalibratedClassifierCV) |

## 9. Churn risk scoring explanation

```
risk_score = round(churn_probability × 100)      # probability 0–1 → score 0–100
```

| Score | Category |
|---|---|
| 0–29 | LOW |
| 30–59 | MEDIUM |
| 60–79 | HIGH |
| 80–100 | CRITICAL |

The bands live in `src/config.py::RISK_BANDS` and are purely presentational —
they relabel the score for humans and never alter the model output. The binary
prediction (`LIKELY_TO_CHURN` vs `NOT_LIKELY_TO_CHURN`) compares the
probability against the selected threshold (0.3826). Business usage: rank
customers by score, fund retention offers top-down until the campaign budget
runs out.

## 10. SHAP explainability

Global importance (mean |SHAP| on the test set, top 10):

| Feature | mean \|SHAP\| |
|---|---|
| IsMonthToMonth | 0.0679 |
| Contract | 0.0628 |
| TenureGroup | 0.0355 |
| InternetService_Fiber optic | 0.0347 |
| tenure | 0.0327 |
| OnlineSecurity_No | 0.0290 |
| TechSupport_No | 0.0231 |
| TotalCharges | 0.0186 |
| AverageChargesPerMonth | 0.0181 |
| PaymentMethod_Electronic check | 0.0179 |

Per-customer explanations list each feature's signed contribution (positive =
pushes toward churn, negative = pushes toward retention). Full details:
`reports/shap_report.md`, plots `reports/figures/shap_summary.png` and
`shap_bar.png`.

> **Caveat:** SHAP explains the *model*, not the world. Feature importance is
> neither correlation nor causation.

## 11. Model limitations

- **Dataset:** a single historical sample from one telecom; results do not
  transfer automatically to other companies or time periods.
- **No time dimension:** the data is a snapshot; true churn prediction would
  use longitudinal behaviour.
- **Recall/precision trade-off:** at the operating threshold, 280 of 777
  predicted churners will not actually churn — retention budgets must account
  for that.
- **Feature ceiling:** only demographic/contract/billing attributes are
  available; support-ticket history, usage logs or NPS scores would likely
  improve discrimination.
- **Static threshold:** 0.3826 is optimal for this validation split; it should
  be re-derived when the model is retrained.

## 12. Data leakage prevention

- Split **before** any fitting; the final test set (1,057 rows) is touched
  exactly once, at evaluation.
- `ColumnTransformer` + `imblearn.Pipeline` fit preprocessing and SMOTE on
  training folds only (cross-validation clones the whole pipeline).
- SMOTE never sees validation or test data.
- Cleaning decisions are deterministic (blank `TotalCharges` → 0.0 for
  tenure-0 customers), not statistics computed across splits.
- No target-derived features; `customerID` is dropped before modelling.

## 13. Future improvements

1. Add time-based (temporal) splits and drift monitoring once real longitudinal
   data is available.
2. Collect richer signals (support tickets, app usage, NPS).
3. Calibrate probabilities with isotonic regression and evaluate with
   reliability diagrams.
4. Cost-sensitive thresholding using an explicit retention-campaign ROI model.
5. Deploy with a model registry, shadow scoring and automated retraining
   triggers (see `reports/TECHNICAL_DOCUMENTATION.md`).

## 14. Repository contents

| Artefact | Path |
|---|---|
| EDA notebook (executed, no errors) | `notebooks/customer_churn_eda.ipynb` |
| Evaluation report | `reports/evaluation_report.md` |
| Model comparison (CSV) | `reports/model_comparison.csv`, `reports/model_comparison_at_threshold.csv` |
| SHAP report | `reports/shap_report.md` |
| Technical documentation | `reports/TECHNICAL_DOCUMENTATION.md` |
| Interview preparation | `reports/INTERVIEW_PREPARATION.md` |
| Saved model | `models/churn_model.joblib`, `models/model_metadata.json` |
| Tests | `tests/` (29 tests) |
| Figures (24) | `reports/figures/` |

## 15. License

MIT — see [LICENSE](LICENSE).
