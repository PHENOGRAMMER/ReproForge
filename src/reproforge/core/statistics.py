
"""Statistical methods for failure reproduction analysis."""

from math import isfinite, sqrt
from statistics import NormalDist

from pydantic import BaseModel, ConfigDict, Field


class WilsonScoreInterval(BaseModel):
    """Two-sided Wilson score confidence interval for a proportion."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    confidence_level: float = Field(gt=0.0, lt=1.0)
    lower_bound: float = Field(ge=0.0, le=1.0)
    upper_bound: float = Field(ge=0.0, le=1.0)


def wilson_score_interval(
    failure_count: int,
    attempt_count: int,
    confidence_level: float = 0.95,
) -> WilsonScoreInterval:
    """Calculate a two-sided Wilson score interval.

    Failure observations are treated as successes when estimating
    the probability of reproducing the target failure.
    """

    if (
        isinstance(failure_count, bool)
        or not isinstance(failure_count, int)
        or failure_count < 0
    ):
        raise ValueError(
            "failure_count must be a non-negative integer."
        )

    if (
        isinstance(attempt_count, bool)
        or not isinstance(attempt_count, int)
        or attempt_count < 1
    ):
        raise ValueError(
            "attempt_count must be a positive integer."
        )

    if failure_count > attempt_count:
        raise ValueError(
            "failure_count cannot exceed attempt_count."
        )

    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not isfinite(confidence_level)
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    observed_rate = failure_count / attempt_count

    alpha = 1.0 - confidence_level

    z_score = NormalDist().inv_cdf(
        1.0 - alpha / 2.0
    )

    z_squared = z_score**2

    denominator = 1.0 + z_squared / attempt_count

    center = (
        observed_rate + z_squared / (2.0 * attempt_count)
    ) / denominator

    margin = (
        z_score
        * sqrt(
            observed_rate * (1.0 - observed_rate)
            / attempt_count
            + z_squared / (4.0 * attempt_count**2)
        )
        / denominator
    )

    lower_bound = (
        0.0
        if failure_count == 0
        else max(0.0, center - margin)
    )
    upper_bound = (
        1.0
        if failure_count == attempt_count
        else min(1.0, center + margin)
    )

    return WilsonScoreInterval(
        confidence_level=confidence_level,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
