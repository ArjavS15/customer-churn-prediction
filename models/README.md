# Models directory

Generated model artifacts (not committed to Git; reproducible via `train.py`):

- `churn_model.joblib`   — serialized preprocessing + estimator pipeline.
- `model_metadata.json`  — model name, training date, feature names, metrics,
  selected threshold, and version.

Regenerate with:

```bash
python -c "from src import train; train.run_full_pipeline()"
```
