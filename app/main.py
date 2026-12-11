"""FastAPI application exposing the churn prediction model.

Endpoints:
    GET  /health         -> service + model status
    POST /predict        -> single-customer prediction
    POST /predict-batch  -> batch prediction

The model is loaded at startup (via a lifespan handler) and reused across
requests.  Swagger UI is available at /docs.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

# Make `src` and `app` importable when launched as `uvicorn app.main:app`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import schemas  # noqa: E402
from app.services import get_predictor, predict_many, predict_one  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model at startup so it is ready before the first request."""
    get_predictor()  # triggers model load
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Predicts customer churn probability, risk score and risk category "
        "using a trained machine-learning model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=schemas.HealthResponse)
def health() -> schemas.HealthResponse:
    """Return service and model health."""
    predictor = get_predictor()
    return schemas.HealthResponse(
        status="ok",
        model_name=predictor.metadata.get("model_name"),
        model_version=predictor.metadata.get("model_version"),
    )


@app.post("/predict", response_model=schemas.PredictionResponse)
def predict(customer: schemas.CustomerFeatures) -> schemas.PredictionResponse:
    """Predict churn for a single customer."""
    try:
        result = predict_one(customer.model_dump())
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.PredictionResponse(**result)


@app.post("/predict-batch", response_model=schemas.BatchPredictionResponse)
def predict_batch(
    request: schemas.BatchPredictionRequest,
) -> schemas.BatchPredictionResponse:
    """Predict churn for a batch of customers."""
    try:
        results = predict_many([c.model_dump() for c in request.customers])
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return schemas.BatchPredictionResponse(
        predictions=[schemas.PredictionResponse(**r) for r in results]
    )
