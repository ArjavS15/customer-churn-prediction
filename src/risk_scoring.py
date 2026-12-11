"""Customer churn risk scoring engine.

Converts a model's churn probability (a float in ``[0, 1]``) into a business
facing risk score (``0-100``) and a risk category.  The mapping is deliberately
simple and transparent:

    risk_score = round(probability * 100)

so a probability of ``0.87`` maps to a risk score of ``87``.  The risk
*category* is a configurable presentation band (LOW / MEDIUM / HIGH / CRITICAL)
that does not change the score or the model; it only relabels output for human
consumption.

The *prediction* (``LIKELY_TO_CHURN`` vs ``NOT_LIKELY_TO_CHURN``) is produced by
comparing the probability to a configurable threshold.  The default threshold
(``0.5``) can be overridden, and the threshold actually used in production is
selected on the validation set and persisted in the model metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

from . import config


@dataclass
class RiskResult:
    """Structured output of the risk scoring engine."""

    churn_probability: float
    risk_score: int
    risk_category: str
    prediction: str
    threshold: float


def probability_to_risk_score(probability: float) -> int:
    """Map a churn probability in ``[0, 1]`` to an integer risk score 0-100."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"probability must be in [0, 1], got {probability}"
        )
    return int(round(probability * 100))


def risk_category_for_score(score: int, bands: object = None) -> str:
    """Assign a risk category to a 0-100 risk score.

    Parameters
    ----------
    score:
        Integer risk score in ``[0, 100]``.
    bands:
        Optional list of ``(low, high, label)`` tuples.  Defaults to
        ``config.RISK_BANDS``.  Bands are inclusive on both ends.
    """
    bands = bands if bands is not None else config.RISK_BANDS
    for low, high, label in bands:
        if low <= score <= high:
            return label
    raise ValueError(f"risk score {score} does not fall in any configured band")


def prediction_label(probability: float, threshold: float) -> str:
    """Return the binary prediction label for a probability and threshold."""
    return "LIKELY_TO_CHURN" if probability >= threshold else "NOT_LIKELY_TO_CHURN"


def score_prediction(
    probability: float,
    threshold: float = config.DEFAULT_THRESHOLD,
    bands: object = None,
) -> RiskResult:
    """Compute the full risk result for a single churn probability.

    Parameters
    ----------
    probability:
        Churn probability from the model (a float in ``[0, 1]``).
    threshold:
        Probability threshold for the binary prediction.
    bands:
        Optional risk bands (see ``risk_category_for_score``).

    Returns
    -------
    RiskResult
        The probability, score, category, and prediction label.
    """
    score = probability_to_risk_score(probability)
    category = risk_category_for_score(score, bands)
    label = prediction_label(probability, threshold)
    return RiskResult(
        churn_probability=float(probability),
        risk_score=score,
        risk_category=category,
        prediction=label,
        threshold=float(threshold),
    )


def score_many(
    probabilities: object,
    threshold: float = config.DEFAULT_THRESHOLD,
    bands: object = None,
) -> list[RiskResult]:
    """Score an iterable of probabilities, returning a list of ``RiskResult``."""
    return [score_prediction(float(p), threshold, bands) for p in probabilities]


def result_to_dict(result: RiskResult) -> dict:
    """Convert a ``RiskResult`` to a plain dict (for JSON serialisation)."""
    return asdict(result)
