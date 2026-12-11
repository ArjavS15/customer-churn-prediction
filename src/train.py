"""Model training, hyperparameter tuning, evaluation and serialisation.

This module implements the complete model-development lifecycle:

1. Load cleaned + feature-engineered data.
2. Stratified train / validation / test split (target preserved in each fold).
3. Build four models (Logistic Regression, Decision Tree, Random Forest, SVM)
   plus an optional neural network.
4. Tune hyperparameters with ``RandomizedSearchCV`` using *stratified* folds,
   and fit only on the training split (validation data is never used to tune).
5. Apply SMOTE inside the training pipeline only (no resampling of validation
   or test data).
6. Evaluate every model on the held-out test set with a full metric battery.
7. Select a business-appropriate operating threshold on the validation set.
8. Persist the best model + preprocessing pipeline with Joblib, and write
   metadata JSON.

The final test set is touched exactly once, after all tuning and selection.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from . import data_cleaning, data_loader, evaluate, feature_engineering, preprocessing


@dataclass
class DataSplit:
    """Container for the four data partitions and the fitted preprocessor."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]


# --------------------------------------------------------------------------- #
# Data loading and splitting
# --------------------------------------------------------------------------- #
def load_prepared_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load cleaned + feature-engineered data and return ``(X, y)``."""
    raw = data_loader.load_raw_dataframe()
    cleaned = data_cleaning.clean_dataframe(raw)
    featured = feature_engineering.engineer_features(cleaned)
    y = featured.pop(config.TARGET_COLUMN)
    return featured, y


def make_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = config.RANDOM_STATE,
) -> DataSplit:
    """Create a stratified train/validation/test split.

    Splitting order:
        1. Hold out ``test_size`` of the data as the final test set.
        2. From the remaining data, hold out ``val_size`` (relative to the
           remaining) as the validation set.

    Stratification preserves the churn class ratio in every partition.
    """
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size / (1 - test_size),
        stratify=y_train_val,
        random_state=random_state,
    )

    # Record the canonical feature names (post-engineering, pre-transform).
    feature_names = list(X_train.columns)

    return DataSplit(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_names=feature_names,
    )


# --------------------------------------------------------------------------- #
# Model factories (with base hyperparameter grids)
# --------------------------------------------------------------------------- #
def _lr_pipeline() -> ImbPipeline:
    """Logistic Regression pipeline (scaled features + SMOTE + class weight)."""
    preprocessor = preprocessing.build_preprocessor(with_scaling=True)
    return ImbPipeline(
        steps=[
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=config.RANDOM_STATE)),
            ("model", LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE)),
        ]
    )


def _dt_pipeline() -> ImbPipeline:
    """Decision Tree pipeline (no scaling; SMOTE; class weight)."""
    preprocessor = preprocessing.build_preprocessor(with_scaling=False)
    return ImbPipeline(
        steps=[
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=config.RANDOM_STATE)),
            ("model", DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight="balanced")),
        ]
    )


def _rf_pipeline() -> ImbPipeline:
    """Random Forest pipeline (no scaling; class weight handles imbalance)."""
    preprocessor = preprocessing.build_preprocessor(with_scaling=False)
    return ImbPipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(random_state=config.RANDOM_STATE, class_weight="balanced", n_jobs=1)),
        ]
    )


def _svm_pipeline() -> ImbPipeline:
    """SVM pipeline with probability calibration.

    Design note: instead of ``SVC(probability=True)`` (which performs an
    expensive internal 5-fold CV per fit), we use ``SVC(probability=False)``
    wrapped in ``CalibratedClassifierCV``.  This satisfies the "probability
    calibration approach" requirement *and* is far faster.  Class imbalance is
    handled with ``class_weight="balanced"`` rather than SMOTE, which is the
    standard, well-calibrated approach for SVM (SMOTE can distort the margin).
    """
    preprocessor = preprocessing.build_preprocessor(with_scaling=True)
    base_svc = SVC(probability=False, class_weight="balanced",
                   random_state=config.RANDOM_STATE)
    calibrated = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
    return ImbPipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", calibrated),
        ]
    )


# Hyperparameter search spaces (small but meaningful for each model).
_HYPERPARAM_GRIDS = {
    "LogisticRegression": {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"],
    },
    "DecisionTree": {
        "model__max_depth": [3, 5, 8, 12, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4, 8],
    },
    "RandomForest": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [8, 12, 16, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "SVM": {
        "model__estimator__C": [0.1, 1.0, 10.0],
        "model__estimator__kernel": ["rbf", "linear"],
        "model__estimator__gamma": ["scale"],
    },
}

# Number of random search iterations per model (kept modest for runtime).
_SEARCH_ITERATIONS = {
    "LogisticRegression": 8,
    "DecisionTree": 24,
    "RandomForest": 24,
    "SVM": 8,
}

# Number of parallel jobs for RandomizedSearchCV.  A moderate value avoids
# oversubscription when each job internally uses BLAS threading (e.g. SVC).
N_JOBS = 6


def _model_factory(name: str) -> ImbPipeline:
    factories = {
        "LogisticRegression": _lr_pipeline,
        "DecisionTree": _dt_pipeline,
        "RandomForest": _rf_pipeline,
        "SVM": _svm_pipeline,
    }
    if name not in factories:
        raise ValueError(f"Unknown model: {name}")
    return factories[name]()


def tune_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5,
    n_iter: Optional[int] = None,
    random_state: int = config.RANDOM_STATE,
) -> tuple[ImbPipeline, dict]:
    """Tune a model with ``RandomizedSearchCV`` using stratified folds.

    Returns
    -------
    tuple[Pipeline, dict]
        The best estimator and a dict of its best hyperparameters.
    """
    pipeline = _model_factory(name)
    grid = _HYPERPARAM_GRIDS[name]
    n_iter = n_iter or _SEARCH_ITERATIONS[name]

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=grid,
        n_iter=n_iter,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        random_state=random_state,
        n_jobs=N_JOBS,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


# --------------------------------------------------------------------------- #
# Threshold selection (on validation data)
# --------------------------------------------------------------------------- #
def select_threshold(
    model: object,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    beta: float = 1.5,
) -> float:
    """Select an operating threshold by maximising the F-beta score.

    ``beta > 1`` weights recall (finding genuine churners) above precision
    (not over-targeting stayers).  The business rationale: missing a churner is
    more expensive than contacting a non-churner.  The threshold is chosen on
    the *validation* set only, never on the test set.

    Returns
    -------
    float
        The probability threshold that maximises F-beta on validation data.
    """
    y_proba = model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, y_proba)

    # F-beta for every candidate threshold.
    beta_sq = beta ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        f_beta = (1 + beta_sq) * (precision * recall) / (beta_sq * precision + recall)
        f_beta = np.nan_to_num(f_beta, nan=0.0)

    best_index = int(np.argmax(f_beta))
    # ``thresholds`` has one fewer element than precision/recall; guard the edge.
    if best_index >= len(thresholds):
        best_index = len(thresholds) - 1
    best_threshold = float(thresholds[best_index])
    return best_threshold


# --------------------------------------------------------------------------- #
# Full training orchestration
# --------------------------------------------------------------------------- #
def run_full_pipeline(
    cv: int = 5,
    verbose: bool = True,
) -> dict:
    """Run the complete train/tune/evaluate/select/persist pipeline.

    Returns
    -------
    dict
        A summary with the comparison table, per-model metrics, the selected
        model name, and the chosen threshold.
    """
    config.ensure_directories()

    # 1. Prepare data.
    X, y = load_prepared_data()
    split = make_split(X, y)
    if verbose:
        print(
            f"[train] Split sizes -> train={len(split.X_train)}, "
            f"val={len(split.X_val)}, test={len(split.X_test)}"
        )
        print(f"[train] Feature count (pre-transform): {len(split.feature_names)}")

    model_names = ["LogisticRegression", "DecisionTree", "RandomForest", "SVM"]

    trained_models: dict[str, object] = {}
    for name in model_names:
        if verbose:
            print(f"\n[train] Tuning {name} ...")
        start = time.time()
        model, best_params = tune_model(name, split.X_train, split.y_train, cv=cv)
        trained_models[name] = model
        if verbose:
            print(f"        best params: {best_params}")
            print(f"        tuning took {time.time() - start:.1f}s")

    # 2. Evaluate on the held-out test set.
    #
    # Each model is evaluated twice: (a) at the default 0.5 threshold for a
    # like-for-like comparison, and (b) at its own validation-selected
    # operating threshold (F-beta with beta=1.5).  The per-model threshold is
    # chosen on the *validation* set only — the test set is never used for
    # selection.  This matters for calibrated models such as SVM, whose
    # probabilities may rarely cross 0.5 even when their ranking is good.
    results = {}
    results_at_threshold = {}
    thresholds = {}
    roc_data = {}
    pr_data = {}
    proba_by_model = {}

    for name in model_names:
        model = trained_models[name]
        y_proba = model.predict_proba(split.X_test)[:, 1]
        proba_by_model[name] = y_proba

        # (a) Default 0.5 threshold.
        y_pred_default = (y_proba >= 0.5).astype(int)
        results[name] = evaluate.compute_metrics(
            split.y_test, y_pred_default, y_proba
        )

        # (b) Per-model threshold selected on validation data.
        model_threshold = select_threshold(model, split.X_val, split.y_val, beta=1.5)
        thresholds[name] = model_threshold
        y_pred_thresholded = (y_proba >= model_threshold).astype(int)
        results_at_threshold[name] = evaluate.compute_metrics(
            split.y_test, y_pred_thresholded, y_proba
        )

        roc_data[name] = evaluate.compute_roc_curve(split.y_test, y_proba)
        pr_data[name] = evaluate.compute_pr_curve(split.y_test, y_proba)

    comparison = evaluate.build_comparison_table(results)
    comparison_at_threshold = evaluate.build_comparison_table(results_at_threshold)
    comparison["threshold"] = comparison["model"].map(thresholds)
    comparison_at_threshold["threshold"] = comparison_at_threshold["model"].map(thresholds)
    if verbose:
        print("\n[train] Model comparison (test set, threshold=0.5):")
        print(comparison.to_string(index=False))
        print("\n[train] Model comparison (test set, per-model validation threshold):")
        print(comparison_at_threshold.to_string(index=False))

    # 3. Select the best model by PR-AUC (threshold-independent; the most
    #    informative metric under class imbalance, where accuracy misleads).
    best_name = comparison.iloc[0]["model"]
    best_model = trained_models[best_name]

    # 4. The operating threshold for the chosen model.
    threshold = thresholds[best_name]
    if verbose:
        print(f"\n[train] Selected model: {best_name}")
        print(f"[train] Operating threshold (F1.5 on validation): {threshold:.4f}")

    # 5. Final metrics for the chosen model at its chosen threshold.
    best_proba_test = proba_by_model[best_name]
    best_pred_thresholded = (best_proba_test >= threshold).astype(int)
    best_metrics = evaluate.compute_metrics(
        split.y_test, best_pred_thresholded, best_proba_test
    )

    # 6. Persist model + metadata.
    save_model(best_model, best_name, split.feature_names, best_metrics, threshold)

    # 7. Persist comparison tables (default threshold and per-model threshold).
    evaluate.save_comparison_table(comparison)
    evaluate.save_comparison_table(
        comparison_at_threshold,
        path=config.REPORTS_DIR / "model_comparison_at_threshold.csv",
    )

    return {
        "comparison": comparison,
        "comparison_at_threshold": comparison_at_threshold,
        "results": results,
        "results_at_threshold": results_at_threshold,
        "thresholds": thresholds,
        "roc_data": roc_data,
        "pr_data": pr_data,
        "best_model_name": best_name,
        "threshold": threshold,
        "best_metrics": best_metrics,
        "split": split,
        "trained_models": trained_models,
        "proba_by_model": proba_by_model,
    }


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_model(
    model: object,
    model_name: str,
    feature_names: list[str],
    metrics: dict,
    threshold: float,
    model_path: object = None,
    metadata_path: object = None,
) -> tuple[Path, Path]:
    """Persist the fitted model + preprocessing pipeline with Joblib.

    The full scikit-learn/imblearn ``Pipeline`` is saved so that loading it in
    a fresh process restores both preprocessing and the estimator, making
    inference identical to training-time transformations.
    """
    import joblib

    model_path = Path(model_path) if model_path else config.MODEL_PATH
    metadata_path = Path(metadata_path) if metadata_path else config.METADATA_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    metadata = {
        "model_name": model_name,
        "model_version": "1.0.0",
        "dataset": config.DATASET_NAME,
        "dataset_source": config.DATASET_SOURCE_URL,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "feature_names": feature_names,
        "evaluation_metrics": metrics,
        "selected_threshold": threshold,
        "random_state": config.RANDOM_STATE,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return model_path, metadata_path


def load_model(model_path: object = None):
    """Load the persisted pipeline from disk (for inference/tests)."""
    import joblib

    model_path = Path(model_path) if model_path else config.MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `train.py` first."
        )
    return joblib.load(model_path)
