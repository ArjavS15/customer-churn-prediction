"""Tests for the trained model, risk scoring, and persistence.

These tests use the *actual* trained model (created by ``train.py``).  They
verify that predictions, probabilities, risk scores and categories are real
outputs of the pipeline — nothing is hardcoded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, risk_scoring, train
from src.prediction import ChurnPredictor


# A valid single-customer record matching the dataset schema.
VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.85,
    "TotalCharges": 1000.0,
}


@pytest.fixture(scope="module")
def predictor():
    """Load the trained model once for the whole module."""
    if not config.MODEL_PATH.exists():
        pytest.skip("Trained model not found; run train.py first.")
    return ChurnPredictor()


# --------------------------------------------------------------------------- #
# Risk scoring (pure functions — no model required)
# --------------------------------------------------------------------------- #
def test_probability_to_risk_score_range():
    assert risk_scoring.probability_to_risk_score(0.0) == 0
    assert risk_scoring.probability_to_risk_score(0.87) == 87
    assert risk_scoring.probability_to_risk_score(1.0) == 100


def test_probability_to_risk_score_rejects_out_of_range():
    with pytest.raises(ValueError):
        risk_scoring.probability_to_risk_score(1.5)
    with pytest.raises(ValueError):
        risk_scoring.probability_to_risk_score(-0.1)


def test_risk_category_assignment():
    assert risk_scoring.risk_category_for_score(10) == "LOW"
    assert risk_scoring.risk_category_for_score(45) == "MEDIUM"
    assert risk_scoring.risk_category_for_score(70) == "HIGH"
    assert risk_scoring.risk_category_for_score(90) == "CRITICAL"


def test_score_prediction_bounds_and_labels():
    result = risk_scoring.score_prediction(0.87, threshold=0.5)
    assert 0.0 <= result.churn_probability <= 1.0
    assert 0 <= result.risk_score <= 100
    assert result.risk_category == "CRITICAL"
    assert result.prediction == "LIKELY_TO_CHURN"

    result_low = risk_scoring.score_prediction(0.10, threshold=0.5)
    assert result_low.prediction == "NOT_LIKELY_TO_CHURN"


# --------------------------------------------------------------------------- #
# Model loading and prediction
# --------------------------------------------------------------------------- #
def test_model_loads(predictor):
    assert predictor.model is not None
    assert predictor.threshold is not None
    assert 0.0 <= predictor.threshold <= 1.0


def test_single_prediction_shape_and_bounds(predictor):
    result = predictor.predict(VALID_CUSTOMER, customer_id="DEMO001")
    assert "churn_probability" in result
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert 0 <= result["risk_score"] <= 100
    assert result["risk_category"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert result["prediction"] in {"LIKELY_TO_CHURN", "NOT_LIKELY_TO_CHURN"}
    assert result["customer_id"] == "DEMO001"


def test_batch_prediction(predictor):
    customers = [
        dict(VALID_CUSTOMER, customer_id="B1"),
        dict(VALID_CUSTOMER, customer_id="B2", tenure=60, Contract="Two year"),
    ]
    results = predictor.predict_batch(customers)
    assert len(results) == 2
    for r in results:
        assert 0.0 <= r["churn_probability"] <= 1.0
        assert 0 <= r["risk_score"] <= 100


def test_invalid_input_raises(predictor):
    invalid = dict(VALID_CUSTOMER)
    del invalid["tenure"]  # missing field
    with pytest.raises(KeyError):
        predictor.predict(invalid)


def test_invalid_value_raises(predictor):
    invalid = dict(VALID_CUSTOMER)
    invalid["SeniorCitizen"] = 5  # out of range
    with pytest.raises(ValueError):
        predictor.predict(invalid)


def test_probabilities_vary_with_features(predictor):
    """The model should rank a risky customer above a clearly stable one."""
    risky = dict(VALID_CUSTOMER)
    stable = dict(
        VALID_CUSTOMER,
        tenure=60,
        Contract="Two year",
        PaymentMethod="Credit card (automatic)",
        MonthlyCharges=25.0,
        InternetService="No",
        OnlineBackup="No internet service",
        OnlineSecurity="No internet service",
        TechSupport="No internet service",
        StreamingTV="No internet service",
        StreamingMovies="No internet service",
    )
    p_risky = predictor.predict(risky)["churn_probability"]
    p_stable = predictor.predict(stable)["churn_probability"]
    assert p_risky > p_stable


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def test_model_metadata_present():
    metadata = config.load_metadata()
    assert metadata, "model_metadata.json is missing or empty."
    for key in ["model_name", "training_date", "feature_names",
                "evaluation_metrics", "selected_threshold"]:
        assert key in metadata


def test_model_reloads_roundtrip():
    """The saved pipeline must load in a fresh process and predict."""
    if not config.MODEL_PATH.exists():
        pytest.skip("Trained model not found; run train.py first.")
    loaded = train.load_model()
    assert loaded is not None
    predictor2 = ChurnPredictor()
    result = predictor2.predict(VALID_CUSTOMER, customer_id="RELOAD")
    assert 0.0 <= result["churn_probability"] <= 1.0
