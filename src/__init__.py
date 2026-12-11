"""Customer churn prediction and risk analysis package.

Public modules:
    config              - paths, constants, seeds, risk bands
    data_loader         - dataset acquisition and validation
    data_cleaning       - deterministic cleaning (TotalCharges, target, text)
    feature_engineering - derived features with business rationale
    preprocessing       - ColumnTransformer / Pipeline (no leakage)
    train               - model training and hyperparameter tuning
    evaluate            - metrics, comparison tables, curves
    explainability      - SHAP and permutation-importance explanations
    risk_scoring        - probability -> risk score -> category
    prediction          - reusable inference interface
"""

__version__ = "1.0.0"
