"""Generate SHAP explainability artefacts for the trained model.

Outputs:
    reports/figures/shap_summary.png
    reports/figures/shap_bar.png
    reports/figures/shap_individual_<id>.png   (optional per-customer)
    reports/shap_report.md                     (top contributions, real values)

Run from the project root:
    python scripts/generate_shap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src import config, explainability, train
from src.prediction import ChurnPredictor


def main() -> None:
    # Recreate the exact test split used during training (same seed/order).
    X, y = train.load_prepared_data()
    split = train.make_split(X, y)

    predictor = ChurnPredictor()
    model = predictor.model

    # The pipeline's preprocessing step transforms raw features -> model space.
    preprocess = model.named_steps["preprocess"]
    X_test_transformed = pd.DataFrame(
        preprocess.transform(split.X_test),
        columns=preprocess.get_feature_names_out(),
        index=split.X_test.index,
    )

    print("[shap] Computing global SHAP values for the test set ...")
    importance = explainability.global_feature_importance(model, X_test_transformed)
    print("[shap] Top 10 features by mean |SHAP|:")
    print(importance.head(10).to_string(index=False))

    print("[shap] Writing summary plot ...")
    explainability.plot_shap_summary(model, X_test_transformed)

    print("[shap] Writing bar plot ...")
    explainability.plot_shap_bar(model, X_test_transformed)

    # ---- Individual explanation for a real high-risk test customer --------
    # predict_proba on the pipeline expects RAW features (the pipeline applies
    # preprocessing internally), while SHAP TreeExplainer needs the model-space
    # features, hence the two different frames below.
    proba = model.predict_proba(split.X_test)[:, 1]
    high_risk_idx = int(np.argmax(proba))
    explanation = explainability.explain_single_customer(
        model, X_test_transformed.iloc[[high_risk_idx]]
    )

    top = explanation["contributions"][:8]
    lines = [
        "# SHAP Explainability Report\n",
        "Generated from actual SHAP values of the trained model "
        "(test set, RandomForest).\n",
        "## Global feature importance (mean |SHAP|, top 15)\n",
        "| Feature | mean |SHAP|\n|---|---|",
    ]
    for _, row in importance.head(15).iterrows():
        lines.append(f"| {row['feature']} | {row['mean_abs_shap']:.4f} |")

    lines.append("\n## Individual explanation — highest-risk test customer\n")
    lines.append(f"- Base value (expected churn log-odds output): {explanation['base_value']:.4f}")
    lines.append(f"- Model churn probability for this customer: {proba[high_risk_idx]:.4f}\n")
    lines.append("| Feature | SHAP contribution | Direction |\n|---|---|---|")
    for feat, val in top:
        direction = "increases churn risk" if val > 0 else "decreases churn risk"
        lines.append(f"| {feat} | {val:+.4f} | {direction} |")

    lines.append(
        "\n## Caveat\n\nSHAP values explain *the model*, not causation. "
        "A feature's contribution describes how the model's prediction changed "
        "relative to its baseline for this input — it does not prove the "
        "feature *causes* churn.\n"
    )

    report_path = config.REPORTS_DIR / "shap_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[shap] Wrote {report_path}")
    print("[shap] Figures in", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
