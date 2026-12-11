# SHAP Explainability Report

Generated from actual SHAP values of the trained model (test set, RandomForest).

## Global feature importance (mean |SHAP|, top 15)

| Feature | mean |SHAP|
|---|---|
| IsMonthToMonth | 0.0679 |
| Contract | 0.0628 |
| TenureGroup | 0.0355 |
| InternetService_Fiber optic | 0.0347 |
| tenure | 0.0327 |
| OnlineSecurity_No | 0.0290 |
| TechSupport_No | 0.0231 |
| TotalCharges | 0.0186 |
| AverageChargesPerMonth | 0.0181 |
| PaymentMethod_Electronic check | 0.0179 |
| MonthlyCharges | 0.0139 |
| InternetService_DSL | 0.0116 |
| OnlineSecurity_No internet service | 0.0087 |
| PaperlessBilling_No | 0.0083 |
| CustomerServiceAdoptionCount | 0.0077 |

## Individual explanation — highest-risk test customer

- Base value (expected churn log-odds output): 0.5014
- Model churn probability for this customer: 0.9348

| Feature | SHAP contribution | Direction |
|---|---|---|
| IsMonthToMonth | +0.0488 | increases churn risk |
| tenure | +0.0487 | increases churn risk |
| Contract | +0.0464 | increases churn risk |
| TenureGroup | +0.0430 | increases churn risk |
| InternetService_Fiber optic | +0.0312 | increases churn risk |
| OnlineSecurity_No | +0.0227 | increases churn risk |
| TotalCharges | +0.0193 | increases churn risk |
| TechSupport_No | +0.0177 | increases churn risk |

## Caveat

SHAP values explain *the model*, not causation. A feature's contribution describes how the model's prediction changed relative to its baseline for this input — it does not prove the feature *causes* churn.
