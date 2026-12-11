"""Explainable AI using SHAP (with permutation-importance fallback).

Provides:

* Global feature importance (SHAP mean |SHAP value| across the test set).
* SHAP summary (beeswarm) plot.
* SHAP bar plot.
* Single-customer explanation: positive/negative contributions to churn risk.
* Permutation importance as an independent, model-agnostic cross-check.

Important caveat (stated in the docs and echoed here): feature importance is a
*model-internal* description of how much a feature moves the prediction.  It is
neither correlation nor causation.  SHAP values describe the model, not the
real world.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config


def compute_shap_values(
    model: object,
    X: pd.DataFrame,
    background: Optional[pd.DataFrame] = None,
    max_evals: int = 500,
) -> object:
    """Compute SHAP values for the given model and data.

    Uses a background sample (or the data itself if small) to approximate the
    expected-value baseline, which keeps computation tractable.
    """
    import shap

    # Tree-based models: fast exact TreeExplainer.
    estimator = _final_estimator(model)
    if _is_tree_model(estimator):
        explainer = shap.TreeExplainer(estimator)
        return explainer.shap_values(X)

    # Non-tree models: KernelExplainer with a sampled background.
    background = _make_background(X, background, max_evals=max_evals)
    explainer = shap.KernelExplainer(estimator.predict_proba, background)
    # KernelExplainer on a big dataset is expensive; sample if needed.
    X_sample = X if len(X) <= max_evals else X.sample(max_evals, random_state=config.RANDOM_STATE)
    shap_values = explainer.shap_values(X_sample, nsamples=100)
    # For binary classification, ``shap_values`` is a list of two arrays.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # positive class (churn)
    return shap_values


def _final_estimator(pipeline) -> object:
    """Return the final estimator from a Pipeline (or the object itself)."""
    if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
        return pipeline.named_steps["model"]
    return pipeline


def _is_tree_model(estimator) -> bool:
    """Return True when the estimator is a tree-based sklearn model."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    return isinstance(estimator, (DecisionTreeClassifier, RandomForestClassifier))


def _make_background(
    X: pd.DataFrame, background: Optional[pd.DataFrame], max_evals: int
) -> pd.DataFrame:
    """Build a background dataset for KernelExplainer."""
    if background is not None:
        return background
    if len(X) <= max_evals:
        return X
    return X.sample(max_evals, random_state=config.RANDOM_STATE)


def global_feature_importance(
    model: object,
    X: pd.DataFrame,
    max_evals: int = 500,
) -> pd.DataFrame:
    """Return a sorted DataFrame of global feature importance (mean |SHAP|).

    Falls back to permutation importance when SHAP cannot be computed.
    """
    try:
        shap_values = compute_shap_values(model, X, max_evals=max_evals)
        values = np.asarray(shap_values)
        if values.ndim == 3:  # some TreeExplainer versions return (n, f, 2)
            values = values[:, :, 1]
        importance = pd.Series(
            np.abs(values).mean(axis=0), index=X.columns
        ).sort_values(ascending=False)
    except Exception:  # noqa: BLE001 - documented fallback
        importance = permutation_importance(model, X, X.index)
    return importance.rename("mean_abs_shap").reset_index().rename(
        columns={"index": "feature"}
    )


def permutation_importance(
    model: object,
    X: pd.DataFrame,
    y: object,
    n_repeats: int = 10,
    scoring: str = "roc_auc",
    random_state: int = config.RANDOM_STATE,
) -> pd.Series:
    """Model-agnostic permutation importance as a cross-check."""
    from sklearn.inspection import permutation_importance as sk_perm_importance

    result = sk_perm_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        scoring=scoring,
        random_state=random_state,
        n_jobs=-1,
    )
    return pd.Series(
        result.importances_mean, index=X.columns
    ).sort_values(ascending=False)


def explain_single_customer(
    model: object,
    X_single: pd.DataFrame,
    feature_names: Optional[list[str]] = None,
) -> dict:
    """Explain a single customer's prediction with SHAP contributions.

    Returns
    -------
    dict
        ``{"contributions": [(feature, shap_value), ...], "base_value": float}``
        where contributions are ordered from largest positive (churn-driving)
        to largest negative (retention-driving).
    """
    import shap

    estimator = _final_estimator(model)
    feature_names = feature_names or list(X_single.columns)

    if _is_tree_model(estimator):
        explainer = shap.TreeExplainer(estimator)
        sv = explainer.shap_values(X_single)
        if isinstance(sv, list):
            sv = sv[1]
        else:
            sv = np.asarray(sv)
            if sv.ndim == 3:  # (n, features, 2) for binary classification
                sv = sv[:, :, 1]
        base = explainer.expected_value
    else:
        # KernelExplainer needs a background; use a small synthetic-ish approach.
        explainer = shap.KernelExplainer(estimator.predict_proba, X_single)
        sv = explainer.shap_values(X_single, nsamples=100)
        if isinstance(sv, list):
            sv = sv[1]
        base = explainer.expected_value

    # Expected value may be a scalar or a per-class array; take the positive
    # (churn) class when it is array-like.
    base_array = np.asarray(base).ravel()
    base = float(base_array[1]) if base_array.size > 1 else float(base_array[0])

    values = np.asarray(sv).reshape(-1)
    contributions = sorted(
        zip(feature_names, values.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return {"contributions": contributions, "base_value": float(base)}


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_shap_summary(model, X, path=None, max_evals=500) -> Path:
    """Generate the SHAP beeswarm summary plot."""
    import shap
    import matplotlib.pyplot as plt

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    estimator = _final_estimator(model)

    if _is_tree_model(estimator):
        explainer = shap.TreeExplainer(estimator)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        else:
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
    else:
        sv = compute_shap_values(model, X, max_evals=max_evals)

    shap.summary_plot(sv, X, show=False, max_display=20)
    path = Path(path) if path else config.FIGURES_DIR / "shap_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_shap_bar(model, X, path=None, max_evals=500) -> Path:
    """Generate the SHAP bar (global importance) plot."""
    import shap
    import matplotlib.pyplot as plt

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    estimator = _final_estimator(model)

    if _is_tree_model(estimator):
        explainer = shap.TreeExplainer(estimator)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        else:
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
    else:
        sv = compute_shap_values(model, X, max_evals=max_evals)

    shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=20)
    path = Path(path) if path else config.FIGURES_DIR / "shap_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path
