"""Central configuration for the customer churn prediction system.

This module holds all project-wide constants: filesystem paths, the random
seed used for reproducibility, column role definitions, and the risk-scoring
presentation bands. Keeping these in one place avoids magic values scattered
across the codebase and makes the pipeline reproducible and easy to audit.
"""

from __future__ import annotations

import json
from pathlib import Path

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
"""Global random seed used for every stochastic operation.

Splitting, SMOTE resampling, and all model random states are derived from this
constant so that a full re-run reproduces identical results on the same data.
"""

# --------------------------------------------------------------------------- #
# Project paths (relative to the project root, two levels above this file)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Canonical file locations
RAW_CSV_FILENAME = "Telco-Customer-Churn.csv"
RAW_CSV_PATH = RAW_DATA_DIR / RAW_CSV_FILENAME
PROCESSED_CSV_PATH = PROCESSED_DATA_DIR / "telco_cleaned.csv"
PROCESSED_FEATURES_PATH = PROCESSED_DATA_DIR / "telco_features.csv"

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
EVALUATION_REPORT_MD = REPORTS_DIR / "evaluation_report.md"

# --------------------------------------------------------------------------- #
# Dataset source
# --------------------------------------------------------------------------- #
DATASET_NAME = "IBM Telco Customer Churn"
DATASET_SOURCE_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
DATASET_ALTERNATE_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
# GitHub Contents API route (api.github.com) — used as the primary download
# source because raw.githubusercontent.com is blocked/unreachable on some
# networks while api.github.com remains accessible.
DATASET_GITHUB_API_URL = (
    "https://api.github.com/repos/IBM/telco-customer-churn-on-icp4d/"
    "contents/data/Telco-Customer-Churn.csv"
)
DATASET_KAGGLE_SLUG = "blastchar/telco-customer-churn"

# --------------------------------------------------------------------------- #
# Schema definitions
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Columns that hold a string such as "" that pandas reads verbatim and that we
# convert to a numeric type.  ``TotalCharges`` is the only one in this dataset.
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Nominal categorical columns (no intrinsic ordering) -> one-hot encoded.
NOMINAL_CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
    "PaymentMethod",
]

# Categorical columns with a genuine natural ordering -> ordinal encoded.
# ``Contract`` ordering is explicit in the business domain.
ORDINAL_CATEGORICAL_COLUMNS = ["Contract"]

# Binary 0/1 columns already numeric; no encoding needed.
BINARY_COLUMNS = ["SeniorCitizen"]

# The complete, ordered list of raw columns the loader expects to find.
EXPECTED_COLUMNS = [
    ID_COLUMN,
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    TARGET_COLUMN,
]

# Ordinal ordering for the ``Contract`` feature (shortest -> longest commitment).
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]

# --------------------------------------------------------------------------- #
# Risk scoring configuration
# --------------------------------------------------------------------------- #
# Presentation bands mapping a 0-100 risk score to a human-readable category.
# These are configurable and do not affect the model; they only label output.
RISK_BANDS = [
    (0, 29, "LOW"),
    (30, 59, "MEDIUM"),
    (60, 79, "HIGH"),
    (80, 100, "CRITICAL"),
]

# Default probability threshold for converting churn probability to a
# binary "LIKELY_TO_CHURN" prediction.  This is overridden by the value chosen
# on the validation set (see ``train.py``) and persisted in the model metadata.
DEFAULT_THRESHOLD = 0.5


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ensure_directories() -> None:
    """Create every directory the pipeline writes to, if it does not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_metadata() -> dict:
    """Load the saved model metadata JSON, or return an empty dict."""
    if not METADATA_PATH.exists():
        return {}
    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)
