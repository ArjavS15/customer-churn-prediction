"""Pydantic schemas for the prediction API.

These schemas perform request-level validation:
* Missing fields -> 422 validation error (Pydantic).
* Numerical range checks (tenure, MonthlyCharges, TotalCharges).
* Categorical value validation via ``Literal``.

The schemas keep the API contract explicit and self-documenting (Swagger).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CustomerFeatures(BaseModel):
    """Raw customer attributes for one prediction."""

    customer_id: Optional[str] = Field(default=None, description="Optional label; not a model feature")

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=100)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=200)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=20000)

    @model_validator(mode="after")
    def _check_total_charges(self):
        """Allow a blank/None TotalCharges (treated as 0.0 downstream)."""
        return self


class PredictionResponse(BaseModel):
    """The prediction response body."""

    customer_id: Optional[str]
    churn_probability: float
    risk_score: int
    risk_category: str
    prediction: str
    threshold: float


class BatchPredictionRequest(BaseModel):
    """A batch of customer feature records."""

    customers: list[CustomerFeatures]


class BatchPredictionResponse(BaseModel):
    """The batch prediction response body."""

    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Health-check response."""

    # Allow "model_*" field names without pydantic's protected-namespace warning.
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
