"""Exploratory Data Analysis.

Produces the standard diagnostic charts and prints key statistics for the IBM
Telco dataset.  All figures are written to ``reports/figures/``.

The functions are written to be reusable from both the notebook and any
standalone script, and they return the computed statistics (not just side-effect
plots) so that findings can be asserted and documented.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend for CI/notebook
import matplotlib.pyplot as plt
import seaborn as sns

from . import config, data_cleaning, data_loader

sns.set_theme(style="whitegrid", context="notebook")


def _figpath(name: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return config.FIGURES_DIR / name


def load_cleaned() -> pd.DataFrame:
    """Load and clean the dataset (without feature engineering)."""
    raw = data_loader.load_raw_dataframe()
    return data_cleaning.clean_dataframe(raw)


# --------------------------------------------------------------------------- #
# Univariate / distribution analyses
# --------------------------------------------------------------------------- #
def churn_distribution(df: pd.DataFrame) -> pd.Series:
    """Churn counts and percentage."""
    counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    return counts


def churn_rate(df: pd.DataFrame) -> float:
    """Overall churn rate (fraction of rows with churn == 1)."""
    return float(df[config.TARGET_COLUMN].mean())


def plot_churn_distribution(df: pd.DataFrame, path: object = None) -> Path:
    """Bar chart: churn vs non-churn counts."""
    path = Path(path) if path else _figpath("churn_distribution.png")
    counts = churn_distribution(df)
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = ["No Churn", "Churn"]
    colors = ["#4C72B0", "#C44E52"]
    bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors)
    for bar, v in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 60,
                f"{v:,}", ha="center", fontsize=11)
    ax.set_ylabel("Number of customers")
    ax.set_title(f"Churn distribution (churn rate = {churn_rate(df):.1%})")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_tenure_distribution(df: pd.DataFrame, path: object = None) -> Path:
    """Histogram of customer tenure."""
    path = Path(path) if path else _figpath("tenure_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["tenure"], bins=30, kde=True, color="#4C72B0", ax=ax)
    ax.set_xlabel("Tenure (months)")
    ax.set_title("Customer tenure distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_monthly_charges_distribution(df: pd.DataFrame, path: object = None) -> Path:
    """Histogram of monthly charges."""
    path = Path(path) if path else _figpath("monthly_charges_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["MonthlyCharges"], bins=30, kde=True, color="#55A868", ax=ax)
    ax.set_xlabel("Monthly charges ($)")
    ax.set_title("Monthly charges distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_total_charges_distribution(df: pd.DataFrame, path: object = None) -> Path:
    """Histogram of total charges."""
    path = Path(path) if path else _figpath("total_charges_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["TotalCharges"], bins=30, kde=True, color="#8172B3", ax=ax)
    ax.set_xlabel("Total charges ($)")
    ax.set_title("Total charges distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Churn vs categorical features
# --------------------------------------------------------------------------- #
def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate (percentage) for each category of ``column``."""
    grouped = (
        df.groupby(column)[config.TARGET_COLUMN]
        .agg(["count", "mean"])
        .rename(columns={"count": "n", "mean": "churn_rate"})
    )
    grouped["churn_rate"] = grouped["churn_rate"] * 100
    return grouped.reset_index()


def plot_churn_by(df: pd.DataFrame, column: str, path: object = None,
                  title: object = None, rotate: int = 0) -> Path:
    """Bar chart of churn rate by a categorical column."""
    path = Path(path) if path else _figpath(f"churn_by_{column}.png")
    rates = churn_rate_by(df, column)
    order = rates.sort_values("churn_rate", ascending=False)[column].tolist()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=rates, x=column, y="churn_rate", order=order,
                color="#C44E52", ax=ax)
    ax.set_ylabel("Churn rate (%)")
    ax.set_title(title or f"Churn rate by {column}")
    if rotate:
        plt.xticks(rotation=rotate, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_churn_by_tenure_group(df: pd.DataFrame, path: object = None) -> Path:
    """Churn rate by binned tenure group."""
    path = Path(path) if path else _figpath("churn_by_tenure_group.png")
    tmp = df.copy()
    tmp["TenureGroup"] = pd.cut(
        tmp["tenure"],
        bins=[0, 12, 24, 48, 72, float("inf")],
        labels=["0-12", "13-24", "25-48", "49-72", "72+"],
        right=True,
        include_lowest=True,
    )
    rates = churn_rate_by(tmp, "TenureGroup")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=rates, x="TenureGroup", y="churn_rate", color="#C44E52", ax=ax)
    ax.set_xlabel("Tenure group (months)")
    ax.set_ylabel("Churn rate (%)")
    ax.set_title("Churn rate by tenure group")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Correlation & outliers
# --------------------------------------------------------------------------- #
def plot_correlation_heatmap(df: pd.DataFrame, path: object = None) -> Path:
    """Correlation heatmap of numerical features."""
    path = Path(path) if path else _figpath("correlation_heatmap.png")
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
                square=True, ax=ax)
    ax.set_title("Correlation of numerical features")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_numerical_boxplots(df: pd.DataFrame, path: object = None) -> Path:
    """Boxplots of numerical features to visualise outliers."""
    path = Path(path) if path else _figpath("numerical_boxplots.png")
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(14, 4.5))
    for ax, col in zip(axes, numeric_cols):
        sns.boxplot(y=df[col], color="#4C72B0", ax=ax)
        ax.set_title(col)
    fig.suptitle("Numerical feature distributions (boxplots)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """IQR-based outlier counts for each numerical column."""
    rows = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append({"column": col, "q1": q1, "q3": q3, "iqr": iqr,
                     "lower_fence": lower, "upper_fence": upper,
                     "outlier_count": n_outliers})
    return pd.DataFrame(rows)


def run_all_eda(df: pd.DataFrame = None) -> dict:
    """Run the full EDA suite and return a summary dict of computed stats.

    This is the single entry point used by the notebook and the tests.
    """
    if df is None:
        df = load_cleaned()

    stats = {
        "shape": df.shape,
        "churn_rate": churn_rate(df),
        "churn_counts": churn_distribution(df).to_dict(),
        "outliers": outlier_summary(df),
        "churn_by_contract": churn_rate_by(df, "Contract"),
        "churn_by_payment": churn_rate_by(df, "PaymentMethod"),
        "churn_by_internet": churn_rate_by(df, "InternetService"),
        "churn_by_senior": churn_rate_by(df, "SeniorCitizen"),
        "churn_by_gender": churn_rate_by(df, "gender"),
        "churn_by_techsupport": churn_rate_by(df, "TechSupport"),
    }

    # Generate figures.
    plot_churn_distribution(df)
    plot_tenure_distribution(df)
    plot_monthly_charges_distribution(df)
    plot_total_charges_distribution(df)
    plot_churn_by(df, "Contract", title="Churn rate by contract type", rotate=30)
    plot_churn_by(df, "PaymentMethod", title="Churn rate by payment method", rotate=30)
    plot_churn_by(df, "InternetService", title="Churn rate by internet service")
    plot_churn_by(df, "SeniorCitizen", title="Churn rate by senior citizen status")
    plot_churn_by(df, "gender", title="Churn rate by gender")
    plot_churn_by(df, "TechSupport", title="Churn rate by tech support")
    plot_churn_by_tenure_group(df)
    plot_correlation_heatmap(df)
    plot_numerical_boxplots(df)

    return stats
