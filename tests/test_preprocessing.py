"""Tests for data loading, cleaning and preprocessing.

These tests use the real dataset where possible and isolated fixtures where
deterministic small inputs make the intent clearer.  No predictions are
hardcoded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data_cleaning, data_loader, preprocessing


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def test_raw_dataset_exists():
    """The raw CSV should be present in data/raw/."""
    assert data_loader.dataset_exists(), (
        "Raw dataset missing. Run the download step or place the CSV in data/raw/."
    )


def test_load_raw_dataframe_shape_and_columns():
    """The raw dataset has the expected dimensions and all required columns."""
    df = data_loader.load_raw_dataframe()
    assert df.shape[0] == 7043
    assert df.shape[1] == 21
    for col in config.EXPECTED_COLUMNS:
        assert col in df.columns


def test_target_distribution():
    """The target should contain only 'Yes'/'No' with a known split."""
    df = data_loader.load_raw_dataframe()
    counts = df["Churn"].value_counts().to_dict()
    assert counts["No"] == 5174
    assert counts["Yes"] == 1869


def test_duplicate_records():
    """There should be no duplicate rows and unique customer IDs."""
    df = data_loader.load_raw_dataframe()
    assert df.duplicated().sum() == 0
    assert df["customerID"].nunique() == len(df)


# --------------------------------------------------------------------------- #
# Data cleaning
# --------------------------------------------------------------------------- #
def test_total_charges_converted_to_float():
    """Blank TotalCharges strings must become 0.0 and the column numeric."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    assert cleaned["TotalCharges"].dtype == np.float64
    # The 11 blank strings correspond to tenure==0 rows and become 0.0.
    assert (cleaned["TotalCharges"] == 0.0).sum() == 11


def test_target_encoded_binary():
    """Churn should map to 0/1 integers."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    assert set(cleaned["Churn"].unique()) == {0, 1}
    assert cleaned["Churn"].dtype == np.int64


def test_no_missing_values_after_cleaning():
    """Cleaning should not introduce or leave missing values."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    assert cleaned.isnull().sum().sum() == 0


def test_inconsistent_categories_none():
    """The canonical dataset has no case/whitespace-inconsistent categories."""
    raw = data_loader.load_raw_dataframe()
    assert data_cleaning.identify_inconsistent_categories(raw) == {}


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_preprocessor_fit_transform():
    """The preprocessor should fit and transform without error."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    from src import feature_engineering

    featured = feature_engineering.engineer_features(cleaned)
    pre = preprocessing.build_preprocessor(with_scaling=True)
    transformed = pre.fit_transform(featured)
    assert transformed.shape[0] == len(featured)
    assert transformed.shape[1] == len(pre.get_feature_names_out())


def test_preprocessor_handles_unknown_category():
    """OneHotEncoder should tolerate an unseen category at inference time."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    from src import feature_engineering

    featured = feature_engineering.engineer_features(cleaned)
    pre = preprocessing.build_preprocessor(with_scaling=True)
    pre.fit(featured)

    # Introduce an unseen gender value (schema violation handled by the caller).
    altered = featured.copy()
    altered.loc[0, "gender"] = "Non-binary"
    transformed = pre.transform(altered)  # should not raise
    assert transformed.shape[0] == len(altered)


def test_feature_alignment_raises_on_missing_column():
    """Alignment check should raise KeyError when a required column is missing."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    from src import feature_engineering

    featured = feature_engineering.engineer_features(cleaned)
    pre = preprocessing.build_preprocessor(with_scaling=True)
    pre.fit(featured)

    missing = featured.drop(columns=["tenure"])
    with pytest.raises(KeyError):
        preprocessing.assert_feature_alignment(pre, missing)
