
"""Statistical methods for failure reproduction analysis."""

from math import isfinite, lgamma, log, log1p, sqrt
from statistics import NormalDist
from typing import Literal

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


class BetaBinomialMixtureConfidenceSequence(BaseModel):
    """Time-uniform confidence sequence for Bernoulli failure outcomes."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    method: Literal["beta_binomial_mixture"] = "beta_binomial_mixture"
    confidence_level: float = Field(gt=0.0, lt=1.0)
    observation_count: int = Field(ge=0)
    failure_count: int = Field(ge=0)
    prior_alpha: float = Field(gt=0.0)
    prior_beta: float = Field(gt=0.0)
    lower_bound: float = Field(ge=0.0, le=1.0)
    upper_bound: float = Field(ge=0.0, le=1.0)


def _log_beta(a: float, b: float) -> float:
    """Calculate the logarithm of the beta function."""

    return lgamma(a) + lgamma(b) - lgamma(a + b)


def _log_beta_mixture_e_value(
    success_count: int,
    attempt_count: int,
    null_probability: float,
    prior_alpha: float,
    prior_beta: float,
) -> float:
    """Calculate the log mixture likelihood ratio under a Bernoulli null."""

    failure_count = attempt_count - success_count

    log_marginal = (
        _log_beta(
            prior_alpha + success_count,
            prior_beta + failure_count,
        )
        - _log_beta(prior_alpha, prior_beta)
    )

    if null_probability == 0.0:
        if success_count > 0:
            return float("inf")

        return log_marginal

    if null_probability == 1.0:
        if failure_count > 0:
            return float("inf")

        return log_marginal

    log_likelihood = (
        success_count * log(null_probability)
        + failure_count * log1p(-null_probability)
    )

    return log_marginal - log_likelihood


def beta_binomial_mixture_confidence_sequence(
    failure_count: int,
    attempt_count: int,
    confidence_level: float = 0.95,
    prior_alpha: float = 0.5,
    prior_beta: float = 0.5,
) -> BetaBinomialMixtureConfidenceSequence:
    """Calculate an anytime-valid Bernoulli confidence sequence.

    Uses a Beta(a, b) mixture likelihood-ratio martingale.

    Under independent Bernoulli observations with a fixed failure
    probability, the resulting interval has time-uniform coverage.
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
        or attempt_count < 0
    ):
        raise ValueError(
            "attempt_count must be a non-negative integer."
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

    for value, name in (
        (prior_alpha, "prior_alpha"),
        (prior_beta, "prior_beta"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(
                f"{name} must be a finite positive number."
            )

    if attempt_count == 0:
        return BetaBinomialMixtureConfidenceSequence(
            confidence_level=confidence_level,
            observation_count=0,
            failure_count=0,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
            lower_bound=0.0,
            upper_bound=1.0,
        )

    observed_rate = failure_count / attempt_count

    log_threshold = -log1p(-confidence_level)

    def log_e_value(probability: float) -> float:
        return _log_beta_mixture_e_value(
            failure_count,
            attempt_count,
            probability,
            prior_alpha,
            prior_beta,
        )

    def bisect_boundary(
        low: float,
        high: float,
        find_lower: bool,
    ) -> float:
        """Find a confidence-set boundary by bisection."""

        for _ in range(100):
            midpoint = (low + high) / 2.0

            if midpoint == low or midpoint == high:
                break

            value = log_e_value(midpoint)

            if find_lower:
                if value > log_threshold:
                    low = midpoint
                else:
                    high = midpoint
            else:
                if value > log_threshold:
                    high = midpoint
                else:
                    low = midpoint

            if high - low <= 1e-12:
                break

        return (low + high) / 2.0

    if failure_count == 0:
        lower_bound = 0.0
    else:
        lower_bound = bisect_boundary(
            0.0,
            observed_rate,
            find_lower=True,
        )

    if failure_count == attempt_count:
        upper_bound = 1.0
    else:
        upper_bound = bisect_boundary(
            observed_rate,
            1.0,
            find_lower=False,
        )

    return BetaBinomialMixtureConfidenceSequence(
        confidence_level=confidence_level,
        observation_count=attempt_count,
        failure_count=failure_count,
        prior_alpha=prior_alpha,
        prior_beta=prior_beta,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
