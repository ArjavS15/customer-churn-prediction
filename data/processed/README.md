# Processed data directory

This directory holds the outputs of the cleaning and feature-engineering steps:

- `telco_cleaned.csv`  — cleaned dataset (TotalCharges numeric, target 0/1).
- `telco_features.csv` — cleaned + feature-engineered dataset.

These files are **generated** by the pipeline (not committed to Git) and are
reproducible by re-running the code.
