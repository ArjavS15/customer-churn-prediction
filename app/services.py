"""Service layer that bridges the API and the prediction model.

The model is loaded **once at application startup** (not per request) and held
in a module-level singleton.  No training happens during API requests.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src` imports resolve regardless of
# the directory the server is launched from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import ChurnPredictor  # noqa: E402


_predictor: ChurnPredictor | None = None


def get_predictor() -> ChurnPredictor:
    """Return the shared predictor, loading it on first use."""
    global _predictor
    if _predictor is None:
        _predictor = ChurnPredictor()
    return _predictor


def predict_one(customer: dict) -> dict:
    """Predict churn for a single validated customer dict."""
    predictor = get_predictor()
    customer_id = customer.pop("customer_id", None)
    return predictor.predict(customer, customer_id=customer_id)


def predict_many(customers: list[dict]) -> list[dict]:
    """Predict churn for a list of validated customer dicts."""
    predictor = get_predictor()
    results = []
    for customer in customers:
        customer_id = customer.pop("customer_id", None)
        results.append(predictor.predict(customer, customer_id=customer_id))
    return results
