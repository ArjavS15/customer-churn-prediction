"""Demonstration of the reusable prediction interface.

Run from the project root:
    python scripts/predict_demo.py

Loads the trained model and produces predictions for a single customer and a
batch of customers.  All outputs come from the actual trained model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prediction import ChurnPredictor


# Example customers (raw feature values, matching the dataset schema).
DEMO_CUSTOMERS = [
    {
        "customer_id": "DEMO001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 105.65,
        "TotalCharges": 105.65,
    },
    {
        "customer_id": "DEMO002",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 25.0,
        "TotalCharges": 1500.0,
    },
]


def main() -> None:
    predictor = ChurnPredictor()
    print(f"Loaded model threshold: {predictor.threshold:.4f}\n")

    print("=== Single prediction ===")
    single = predictor.predict(
        {k: v for k, v in DEMO_CUSTOMERS[0].items() if k != "customer_id"},
        customer_id=DEMO_CUSTOMERS[0]["customer_id"],
        explain=True,
    )
    print(json.dumps(single, indent=2))

    print("\n=== Batch prediction ===")
    batch = predictor.predict_batch(DEMO_CUSTOMERS)
    for result in batch:
        print(
            f"{result['customer_id']:<10} prob={result['churn_probability']:.4f}  "
            f"score={result['risk_score']:>3}  {result['risk_category']:<8}  "
            f"{result['prediction']}"
        )


if __name__ == "__main__":
    main()
