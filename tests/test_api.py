"""Tests for the FastAPI endpoints (using Starlette's TestClient).

These tests exercise the real endpoints against the real model.  They are
skipped when the model has not been trained yet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config

# FastAPI TestClient requires httpx.
try:
    from fastapi.testclient import TestClient
    _HAS_TESTCLIENT = True
except Exception:  # noqa: BLE001 - httpx may be absent
    _HAS_TESTCLIENT = False


VALID_CUSTOMER = {
    "customer_id": "API001",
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
def client():
    if not _HAS_TESTCLIENT:
        pytest.skip("httpx not installed; cannot run API tests.")
    if not config.MODEL_PATH.exists():
        pytest.skip("Trained model not found; run train.py first.")
    from app.main import app
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.skipif(not _HAS_TESTCLIENT, reason="httpx not installed")
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"


@pytest.mark.skipif(not _HAS_TESTCLIENT, reason="httpx not installed")
def test_single_prediction(client):
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert 0 <= body["risk_score"] <= 100
    assert body["customer_id"] == "API001"


@pytest.mark.skipif(not _HAS_TESTCLIENT, reason="httpx not installed")
def test_batch_prediction(client):
    payload = {"customers": [VALID_CUSTOMER, dict(VALID_CUSTOMER, customer_id="API002")]}
    response = client.post("/predict-batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2


@pytest.mark.skipif(not _HAS_TESTCLIENT, reason="httpx not installed")
def test_invalid_request_missing_field(client):
    bad = dict(VALID_CUSTOMER)
    bad.pop("tenure")
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


@pytest.mark.skipif(not _HAS_TESTCLIENT, reason="httpx not installed")
def test_invalid_request_bad_category(client):
    bad = dict(VALID_CUSTOMER)
    bad["gender"] = "Unknown"
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


@pytest.mark.skipif(not _HAS_TESTCLIENT, reason="httpx not installed")
def test_invalid_request_bad_numeric(client):
    bad = dict(VALID_CUSTOMER)
    bad["MonthlyCharges"] = -10
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
