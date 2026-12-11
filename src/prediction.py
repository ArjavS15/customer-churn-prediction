"""Reusable prediction interface.

Wraps the persisted model + preprocessing pipeline behind a simple, validated
interface.  The interface:

1. Loads the saved pipeline (preprocessing + estimator) once.
2. Validates input features against the expected schema.
3. Applies identical preprocessing to that used at training time.
4. Produces churn probability, risk score, risk category, and prediction label.
5. Optionally attaches SHAP-based explanations.

Customer IDs are accepted purely as labels and are **never** used as model
features.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from . import config
from . import data_cleaning, feature_engineering, risk_scoring
from .train import load_model


class ChurnPredictor:
    """A loaded, ready-to-use churn prediction model."""

    def __init__(
        self,
        model_path: object = None,
        metadata_path: object = None,
    ):
        """Load the model and its metadata.

        Parameters
        ----------
        model_path:
            Path to the Joblib pipeline.  Defaults to ``config.MODEL_PATH``.
        metadata_path:
            Path to the metadata JSON.  Defaults to ``config.METADATA_PATH``.
        """
        self.model = load_model(model_path)
        self.metadata = config.load_metadata() if metadata_path is None else _read_json(metadata_path)
        self.threshold = self.metadata.get(
            "selected_threshold", config.DEFAULT_THRESHOLD
        )

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_single_record(record: dict) -> None:
        """Validate that a single customer record has all required fields.

        Raises ``KeyError`` naming any missing required column.  Range/category
        validation is handled by the caller (the API layer via Pydantic, or the
        direct interface via ``_validate_values``).
        """
        required = _required_raw_columns()
        missing = [col for col in required if col not in record]
        if missing:
            raise KeyError(f"Missing required fields: {missing}")

    @staticmethod
    def _validate_values(record: dict) -> None:
        """Validate numeric ranges and categorical values for a record."""
        # Numeric range checks.
        if not (0 <= int(record["tenure"]) <= 100):
            raise ValueError("tenure must be in [0, 100]")
        if not (0 <= float(record["MonthlyCharges"]) <= 200):
            raise ValueError("MonthlyCharges must be in [0, 200]")
        if "TotalCharges" in record:
            total = _to_float(record["TotalCharges"])
            if not (0 <= total <= 20000):
                raise ValueError("TotalCharges must be in [0, 20000]")
        if int(record["SeniorCitizen"]) not in (0, 1):
            raise ValueError("SeniorCitizen must be 0 or 1")

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(
        self,
        customer: dict,
        customer_id: Optional[str] = None,
        explain: bool = False,
    ) -> dict:
        """Predict churn for a single customer.

        Parameters
        ----------
        customer:
            Dict of raw feature values (one row).
        customer_id:
            Optional label, returned verbatim (not used as a feature).
        explain:
            When True, attach SHAP contribution details.

        Returns
        -------
        dict
            ``customer_id``, ``churn_probability``, ``risk_score``,
            ``risk_category``, ``prediction``, and (if requested) ``explanation``.
        """
        self._validate_single_record(customer)
        self._validate_values(customer)

        features = self._prepare_features(pd.DataFrame([customer]))
        probability = float(self.model.predict_proba(features)[0, 1])
        risk = risk_scoring.score_prediction(probability, self.threshold)

        result = {
            "customer_id": customer_id,
            "churn_probability": round(probability, 4),
            "risk_score": risk.risk_score,
            "risk_category": risk.risk_category,
            "prediction": risk.prediction,
            "threshold": self.threshold,
        }
        if explain:
            result["explanation"] = self.explain(customer)
        return result

    def predict_batch(
        self,
        customers: list[dict],
        explain: bool = False,
    ) -> list[dict]:
        """Predict churn for a list of customers.

        Each dict in ``customers`` may optionally contain a ``customer_id`` key
        that is returned verbatim and not used as a feature.
        """
        results = []
        for customer in customers:
            customer_id = customer.pop("customer_id", None)
            results.append(
                self.predict(customer, customer_id=customer_id, explain=explain)
            )
        return results

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _prepare_features(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Replicate the training-time cleaning + engineering + transform."""
        cleaned = data_cleaning.clean_dataframe(raw_df)
        featured = feature_engineering.engineer_features(cleaned)
        # The pipeline's ColumnTransformer selects/orders columns itself, but we
        # must ensure all expected feature columns exist.
        from .preprocessing import assert_feature_alignment
        assert_feature_alignment(self.model.named_steps["preprocess"], featured)
        return featured

    def explain(self, customer: dict) -> dict:
        """Return SHAP contributions for a single customer."""
        from . import explainability

        features = self._prepare_features(pd.DataFrame([customer]))
        # Transform through the preprocessing step so SHAP sees final features.
        preprocess = self.model.named_steps["preprocess"]
        transformed = pd.DataFrame(
            preprocess.transform(features),
            columns=preprocess.get_feature_names_out(),
        )
        explanation = explainability.explain_single_customer(
            self.model, transformed
        )
        return {
            "base_value": explanation["base_value"],
            "top_contributions": [
                {"feature": feat, "shap_value": round(val, 4)}
                for feat, val in explanation["contributions"][:10]
            ],
        }


# --------------------------------------------------------------------------- #
# Module-level helpers
# --------------------------------------------------------------------------- #
def _required_raw_columns() -> list[str]:
    """The raw columns a single customer record must provide."""
    return [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges",
    ]


def _to_float(value) -> float:
    """Convert a value to float, treating blank strings as 0.0."""
    if isinstance(value, str) and value.strip() == "":
        return 0.0
    return float(value)


def _read_json(path: object) -> dict:
    import json
    from pathlib import Path

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# Convenience: a singleton-like factory
# --------------------------------------------------------------------------- #
def create_predictor() -> ChurnPredictor:
    """Create a ``ChurnPredictor`` from the default model paths."""
    return ChurnPredictor()
