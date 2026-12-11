"""Feature engineering.

Derived features are kept to a small, business-justified set.  Every feature
below is computed from the *raw* customer attributes only and never touches the
target, so no target leakage is introduced.  Each feature is motivated by a
churn-retention hypothesis stated in the docstrings and in the technical
documentation.

Derived features:
    TenureGroup                     binned tenure (ordinal, ordered)
    AverageChargesPerMonth          TotalCharges / max(tenure, 1)
    NumberOfAdditionalServices      count of add-on services adopted
    HasInternetService              binary flag (0/1)
    IsMonthToMonth                  binary flag (0/1)
    HighMonthlyCharges              binary flag: monthly charges >= median
    CustomerServiceAdoptionCount    count of support services (OnlineSecurity,
                                    OnlineBackup, DeviceProtection, TechSupport)
"""

from __future__ import annotations

import pandas as pd

from . import config

# The four columns that represent optional *support* services.  These services
# (security, backup, device protection, tech support) are proxies for how
# "invested" a customer is in the relationship and are expected to correlate
# with retention.
_SUPPORT_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]

# The six optional *content* services (support + streaming).  A broader count
# that captures overall product adoption.
_ALL_ADDON_SERVICES = _SUPPORT_SERVICES + ["StreamingTV", "StreamingMovies"]

# Tenure bins (in months), each with a human-readable label.  Ordered bins.
_TENURE_BINS = [0, 12, 24, 48, 72, float("inf")]
_TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72", "72+"]

_BINARY_YES_NO = {"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0}


def _count_yes(series: pd.Series) -> pd.Series:
    """Map a yes/no-style categorical column to 1 for 'Yes', else 0."""
    return series.map(_BINARY_YES_NO).fillna(0).astype("int64")


def add_tenure_group(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Bin ``tenure`` into ordered groups.

    Rationale: churn risk is strongly non-linear in tenure.  New customers
    (0-12 months) churn far more often; binning lets a linear model capture a
    step-like relationship without polynomial expansion.
    """
    dataframe = dataframe.copy()
    dataframe["TenureGroup"] = pd.cut(
        dataframe["tenure"],
        bins=_TENURE_BINS,
        labels=_TENURE_LABELS,
        right=True,
        include_lowest=True,
    )
    return dataframe


def add_average_charges_per_month(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Compute ``TotalCharges / max(tenure, 1)``.

    Rationale: normalises total spend by tenure so that two customers with the
    same lifetime value but very different tenures are comparable.  It is only
    mildly redundant with ``MonthlyCharges`` (it differs because of discounts,
    plan changes and proration), so it is retained as an informative feature.
    """
    dataframe = dataframe.copy()
    safe_tenure = dataframe["tenure"].clip(lower=1)
    dataframe["AverageChargesPerMonth"] = (
        dataframe["TotalCharges"] / safe_tenure
    ).round(2)
    return dataframe


def add_number_of_additional_services(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Count how many of the six add-on services the customer has adopted.

    Rationale: customers who subscribe to several add-on services are more
    "sticky"; the count is a compact single-number summary of adoption depth.
    """
    dataframe = dataframe.copy()
    dataframe["NumberOfAdditionalServices"] = sum(
        _count_yes(dataframe[col]) for col in _ALL_ADDON_SERVICES
    )
    return dataframe


def add_customer_service_adoption_count(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Count how many of the four *support* services are adopted.

    Rationale: support services in particular (as opposed to streaming) proxy
    for the customer's perceived switching cost and are hypothesised to be the
    strongest retention signal among the add-ons.
    """
    dataframe = dataframe.copy()
    dataframe["CustomerServiceAdoptionCount"] = sum(
        _count_yes(dataframe[col]) for col in _SUPPORT_SERVICES
    )
    return dataframe


def add_has_internet_service(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Binary flag for whether the customer has internet service at all."""
    dataframe = dataframe.copy()
    dataframe["HasInternetService"] = (
        dataframe["InternetService"].ne("No").astype("int64")
    )
    return dataframe


def add_is_month_to_month(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Binary flag for whether the customer is on a month-to-month contract."""
    dataframe = dataframe.copy()
    dataframe["IsMonthToMonth"] = (
        dataframe["Contract"].eq("Month-to-month").astype("int64")
    )
    return dataframe


def add_high_monthly_charges(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Binary flag for whether monthly charges are at/above the dataset median.

    Rationale: above-median monthly spend is a simple, interpretable risk
    signal that a linear model can use directly.  The threshold is the *median*
    of the input data (not the target), so it carries no target leakage; the
    exact threshold is captured for reproducibility in the documentation.
    """
    dataframe = dataframe.copy()
    median = dataframe["MonthlyCharges"].median()
    dataframe["HighMonthlyCharges"] = (
        dataframe["MonthlyCharges"].ge(median).astype("int64")
    )
    # Store the threshold as a dataframe attribute for traceability.
    dataframe.attrs["high_monthly_charges_threshold"] = float(median)
    return dataframe


def engineer_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature-engineering sequence and drop the identifier.

    ``customerID`` is dropped here because it is a unique key that carries no
    predictive signal and would otherwise allow a model to overfit to specific
    rows.  It is *not* a model feature.
    """
    dataframe = dataframe.copy()
    dataframe = add_tenure_group(dataframe)
    dataframe = add_average_charges_per_month(dataframe)
    dataframe = add_number_of_additional_services(dataframe)
    dataframe = add_customer_service_adoption_count(dataframe)
    dataframe = add_has_internet_service(dataframe)
    dataframe = add_is_month_to_month(dataframe)
    dataframe = add_high_monthly_charges(dataframe)
    # Drop the identifier when present.  Training frames always carry
    # ``customerID``; inference records (single-customer prediction) do not,
    # hence ``errors="ignore"`` keeps both paths identical without branching.
    dataframe = dataframe.drop(columns=[config.ID_COLUMN], errors="ignore")
    return dataframe


# --------------------------------------------------------------------------- #
# Column role definitions for the preprocessing pipeline
# --------------------------------------------------------------------------- #
def feature_column_roles() -> dict:
    """Return the ordered column role mapping used by ``preprocessing``.

    This centralises the feature catalog so that the preprocessing pipeline,
    the training script, and the prediction interface all agree on the exact
    set of features and their types.
    """
    engineered_numeric = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "AverageChargesPerMonth",
        "NumberOfAdditionalServices",
        "CustomerServiceAdoptionCount",
    ]
    engineered_binary = [
        "SeniorCitizen",
        "HasInternetService",
        "IsMonthToMonth",
        "HighMonthlyCharges",
    ]
    # Ordinal (ordered) categorical features.
    ordinal_categorical = ["Contract", "TenureGroup"]

    # Nominal categorical features: all original nominal columns that remain.
    nominal_categorical = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "PaperlessBilling",
        "PaymentMethod",
    ]

    return {
        "numeric": engineered_numeric,
        "binary": engineered_binary,
        "ordinal_categorical": ordinal_categorical,
        "nominal_categorical": nominal_categorical,
    }
