"""Model evaluation.

Computes the full battery of classification metrics, builds a model comparison
table, and generates the standard visualisations (accuracy bars, precision/
recall bars, ROC curves, PR curves, confusion matrices, feature importance).

The module deliberately separates metric *computation* (pure functions) from
metric *visualisation* (which writes to ``reports/figures/``) so that the
numbers can be unit-tested independently of Matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from . import config


def compute_metrics(y_true: object, y_pred: object, y_proba: object) -> dict:
    """Compute the standard classification metrics for a single model.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels (0/1).
    y_pred:
        Predicted binary labels (0/1) after thresholding.
    y_proba:
        Predicted probability of the positive class (churn=1).

    Returns
    -------
    dict
        Keys: accuracy, precision, recall, f1, roc_auc, pr_auc, tn, fp, fn, tp.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_proba = np.asarray(y_proba).ravel()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_comparison_table(results: dict) -> pd.DataFrame:
    """Build a tidy comparison table from ``{model_name: metrics_dict}``.

    Parameters
    ----------
    results:
        Mapping of model name to the dict returned by ``compute_metrics``.

    Returns
    -------
    pandas.DataFrame
        One row per model, columns = the six headline metrics.
    """
    rows = []
    for name, metrics in results.items():
        rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
            }
        )
    table = pd.DataFrame(rows)
    table = table.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return table


def save_comparison_table(table: pd.DataFrame, path: object = None) -> Path:
    """Persist the comparison table to CSV (default ``reports/model_comparison.csv``)."""
    path = path or config.MODEL_COMPARISON_CSV
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def classification_report_dict(y_true: object, y_pred: object) -> dict:
    """Return ``classification_report`` as a dict (for the technical report)."""
    return classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )


# --------------------------------------------------------------------------- #
# Visualisation helpers (Matplotlib/Seaborn)
# --------------------------------------------------------------------------- #
def _ensure_figures_dir() -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return config.FIGURES_DIR


def plot_metric_comparison(table: pd.DataFrame, path: object = None) -> Path:
    """Bar charts comparing accuracy, precision, recall and F1 across models."""
    import matplotlib.pyplot as plt

    metrics = ["accuracy", "precision", "recall", "f1"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4), sharey=False)
    for ax, metric in zip(axes, metrics):
        values = table[metric]
        ax.bar(table["model"], values, color="#4C72B0")
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=45)
        for i, v in enumerate(values):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.suptitle("Model Comparison: Accuracy, Precision, Recall, F1", fontsize=13)
    fig.tight_layout()

    path = Path(path) if path else config.FIGURES_DIR / "model_metric_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_curves(
    roc_data: dict,
    path: object = None,
) -> Path:
    """Plot ROC curves for multiple models.

    Parameters
    ----------
    roc_data:
        Mapping of model name to ``(fpr, tpr, auc)`` tuples.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random (AUC=0.5)")
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    path = Path(path) if path else config.FIGURES_DIR / "roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pr_curves(
    pr_data: dict,
    path: object = None,
) -> Path:
    """Plot Precision-Recall curves for multiple models.

    Parameters
    ----------
    pr_data:
        Mapping of model name to ``(precision, recall, pr_auc)`` tuples.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (precision, recall, pr_auc) in pr_data.items():
        ax.plot(recall, precision, label=f"{name} (PR-AUC={pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)

    path = Path(path) if path else config.FIGURES_DIR / "pr_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(
    y_true: object,
    y_pred: object,
    title: str = "Confusion Matrix",
    path: object = None,
) -> Path:
    """Plot a single confusion matrix."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    path = Path(path) if path else config.FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_roc_curve(y_true: object, y_proba: object) -> tuple:
    """Return ``(fpr, tpr, auc)`` for a single model."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return fpr, tpr, float(roc_auc_score(y_true, y_proba))


def compute_pr_curve(y_true: object, y_proba: object) -> tuple:
    """Return ``(precision, recall, pr_auc)`` for a single model."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return precision, recall, float(average_precision_score(y_true, y_proba))
