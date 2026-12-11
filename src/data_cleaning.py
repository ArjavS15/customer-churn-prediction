"""Data cleaning and validation.

Cleaning is deliberately separated from loading so that the raw file stays
byte-for-byte untouched and every transformation is reproducible and auditable.

The only genuine data-quality issue in the IBM Telco dataset is that
``TotalCharges`` contains 11 blank strings (``""``).  These correspond to
customers with ``tenure == 0`` (brand-new customers whose first bill has not
been posted yet), so the correct, business-consistent fix is to set those
values to ``0.0`` rather than dropping rows or imputing a mean/median.  This is
a *deterministic* correction, not a learned one, so it cannot leak information
from the target into training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Inspection helpers
# --------------------------------------------------------------------------- #
def identify_blank_strings(dataframe: pd.DataFrame) -> pd.Series:
    """Return, per column, the number of blank/whitespace-only string values."""
    blanks = {}
    for col in dataframe.columns:
        if dataframe[col].dtype == object or dataframe[col].dtype == "str":
            blanks[col] = int(dataframe[col].astype(str).str.strip().eq("").sum())
    return pd.Series(blanks, dtype="int64")


def identify_inconsistent_categories(dataframe: pd.DataFrame) -> dict:
    """Report any categorical column whose unique values look inconsistent.

    "Inconsistent" here means values that differ only by case or surrounding
    whitespace (e.g. ``"yes"`` vs ``"Yes"``).  The canonical Telco dataset is
    already clean, but the check documents the procedure and guards against a
    silently altered file.
    """
    inconsistent = {}
    for col in dataframe.columns:
        if col in (config.ID_COLUMN, config.TARGET_COLUMN):
            continue
        if col in config.NUMERIC_COLUMNS:
            continue
        values = [str(v).strip() for v in dataframe[col].dropna().unique()]
        lowered = {v.lower() for v in values}
        # A column is inconsistent when normalising case merges distinct values.
        if len(lowered) < len(values):
            inconsistent[col] = sorted(values)
    return inconsistent


# --------------------------------------------------------------------------- #
# Cleaning functions
# --------------------------------------------------------------------------- #
def convert_total_charges(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert ``TotalCharges`` to a numeric dtype, fixing blank strings.

    Blank strings are mapped to ``0.0`` (see module docstring for rationale).
    Any remaining non-numeric value raises ``ValueError`` so that silently
    corrupted data never passes through unnoticed.
    """
    dataframe = dataframe.copy()
    raw = dataframe["TotalCharges"].astype(str).str.strip()

    # Coerce, capturing which values failed to parse.
    converted = pd.to_numeric(raw, errors="coerce")
    blank = raw.eq("")
    coerced_invalid = converted.isna() & ~blank

    if coerced_invalid.any():
        bad_values = raw[coerced_invalid].unique()
        raise ValueError(
            f"TotalCharges contains non-numeric, non-blank values: {bad_values}"
        )

    converted[blank] = 0.0
    dataframe["TotalCharges"] = converted.astype("float64")
    return dataframe


def convert_binary_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``SeniorCitizen`` stays as a 0/1 integer column."""
    dataframe = dataframe.copy()
    dataframe["SeniorCitizen"] = pd.to_numeric(
        dataframe["SeniorCitizen"], errors="raise"
    ).astype("int64")
    return dataframe


def encode_target(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Map the target ``Churn`` to binary: ``No -> 0``, ``Yes -> 1``.

    Inference records (single-customer prediction) carry no target column, so
    the function is a no-op in that case — cleaning stays identical between
    training and inference without special-casing at the call site.
    """
    dataframe = dataframe.copy()
    if config.TARGET_COLUMN not in dataframe.columns:
        return dataframe
    dataframe[config.TARGET_COLUMN] = dataframe[config.TARGET_COLUMN].map(
        {"No": 0, "Yes": 1}
    ).astype("int64")
    return dataframe


def standardise_text(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Strip surrounding whitespace from every string/categorical cell."""
    dataframe = dataframe.copy()
    for col in dataframe.columns:
        if dataframe[col].dtype == object or dataframe[col].dtype == "str":
            dataframe[col] = dataframe[col].astype(str).str.strip()
    return dataframe


def clean_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply the full deterministic cleaning sequence to the raw dataframe.

    Returns
    -------
    pandas.DataFrame
        A cleaned dataframe with numeric ``TotalCharges``, a 0/1 target, and
        whitespace-trimmed categorical values.  ``customerID`` is retained at
        this stage (it is dropped later during feature engineering) so that the
        cleaned dataset remains traceable to its source rows.
    """
    dataframe = standardise_text(dataframe)
    dataframe = convert_total_charges(dataframe)
    dataframe = convert_binary_columns(dataframe)
    dataframe = encode_target(dataframe)
    return dataframe


def clean_and_save(
    dataframe: pd.DataFrame,
    output_path: Optional[object] = None,
) -> pd.DataFrame:
    """Clean the raw dataframe and persist the result to ``data/processed/``.

    Parameters
    ----------
    dataframe:
        Raw dataframe from ``data_loader.load_raw_dataframe``.
    output_path:
        Destination path.  Defaults to ``config.PROCESSED_CSV_PATH``.

    Returns
    -------
    pandas.DataFrame
        The cleaned dataframe (also written to disk).
    """
    cleaned = clean_dataframe(dataframe)
    output_path = output_path or config.PROCESSED_CSV_PATH
    output_path = Path(output_path) if not isinstance(output_path, Path) else output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    return cleaned


def validate_numerical_ranges(dataframe: pd.DataFrame) -> None:
    """Sanity-check that numeric columns fall inside plausible business ranges."""
    checks = {
        "tenure": (0, 100),
        "MonthlyCharges": (0, 200),
        "TotalCharges": (0, 20_000),
    }
    for col, (low, high) in checks.items():
        if col not in dataframe.columns:
            continue
        series = dataframe[col]
        if (series < low).any() or (series > high).any():
            outliers = series[(series < low) | (series > high)]
            raise ValueError(
                f"{col} has values outside the expected range [{low}, {high}]: "
                f"{outliers.head(5).tolist()}"
            )
