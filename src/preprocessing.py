"""Preprocessing pipeline.

This module builds a scikit-learn ``ColumnTransformer`` that turns the raw
(cleaned + feature-engineered) dataframe into a numeric feature matrix ready
for a model.  The transformer is the single source of truth for preprocessing
and is fitted **only** on the training split, then persisted alongside the
model so that training and inference apply identical transformations.

Design decisions
----------------
* One-Hot Encoding for nominal categorical features (no false ordering).
* Ordinal Encoding only for ``Contract`` and ``TenureGroup``, which have a
  genuine, business-defined order.
* ``StandardScaler`` for numeric features used by distance/smooth models
  (Logistic Regression, SVM).  Tree models do not need scaling, so we keep a
  *separate* unscaled pipeline for them.
* ``handle_unknown="ignore"`` on the one-hot encoder so the pipeline is robust
  to an unseen category at inference time.
* Binary 0/1 features pass through unchanged.
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .feature_engineering import feature_column_roles


def _roles() -> dict:
    return feature_column_roles()


def build_preprocessor(with_scaling: bool = True) -> ColumnTransformer:
    """Construct the feature preprocessing ``ColumnTransformer``.

    Parameters
    ----------
    with_scaling:
        When True, numeric features are standardised.  Pass False for
        tree-based models (Random Forest, Decision Tree), which are invariant
        to monotonic scaling.

    Returns
    -------
    ColumnTransformer
        An *unfitted* transformer to be fitted on training data only.
    """
    roles = _roles()

    numeric_transformer = (
        Pipeline([("scaler", StandardScaler())]) if with_scaling else "passthrough"
    )

    binary_transformer = "passthrough"

    # Ordinal encoders: explicit category ordering, unknown categories handled
    # safely by moving them to the end (drop then encode as -1 is avoided;
    # unknown categories cannot occur here because categories are fixed).
    contract_encoder = OrdinalEncoder(
        categories=[["Month-to-month", "One year", "Two year"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    tenure_encoder = OrdinalEncoder(
        categories=[["0-12", "13-24", "25-48", "49-72", "72+"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    nominal_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype="float64",
    )

    transformers = [
        ("numeric", numeric_transformer, roles["numeric"]),
        ("binary", binary_transformer, roles["binary"]),
        ("contract", contract_encoder, ["Contract"]),
        ("tenure_group", tenure_encoder, ["TenureGroup"]),
        ("nominal", nominal_encoder, roles["nominal_categorical"]),
    ]

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return the ordered output feature names of a fitted preprocessor."""
    return list(preprocessor.get_feature_names_out())


def transform_features(
    preprocessor: ColumnTransformer, dataframe: pd.DataFrame
) -> pd.DataFrame:
    """Apply a fitted preprocessor to a dataframe and return a DataFrame.

    Returning a DataFrame (rather than a bare array) keeps column names aligned
    with the model, which is important for SHAP explanations and for the
    prediction interface.
    """
    columns = get_feature_names(preprocessor)
    transformed = preprocessor.transform(dataframe)
    return pd.DataFrame(transformed, columns=columns, index=dataframe.index)


def assert_feature_alignment(
    preprocessor: ColumnTransformer, dataframe: pd.DataFrame
) -> None:
    """Ensure every role column is present in ``dataframe``.

    Raises ``KeyError`` with a clear message if a required feature is missing,
    which guards against a schema drift between training and inference.
    """
    roles = _roles()
    required: list[str] = []
    for group in (
        "numeric",
        "binary",
        "ordinal_categorical",
        "nominal_categorical",
    ):
        required.extend(roles[group])

    missing = [col for col in required if col not in dataframe.columns]
    if missing:
        raise KeyError(
            f"Input dataframe is missing required feature columns: {missing}"
        )


def _ordered_feature_names() -> list[str]:
    """Return the canonical ordered list of *raw* model features (pre-transform)."""
    roles = _roles()
    return (
        roles["numeric"]
        + roles["binary"]
        + roles["ordinal_categorical"]
        + roles["nominal_categorical"]
    )
