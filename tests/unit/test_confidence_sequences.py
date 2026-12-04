from itertools import product

import pytest

from reproforge.core.statistics import (
    BetaBinomialMixtureConfidenceSequence,
    beta_binomial_mixture_confidence_sequence,
)


def test_confidence_sequence_for_four_failures_in_five_attempts():
    interval = beta_binomial_mixture_confidence_sequence(4, 5)

    assert isinstance(
        interval,
        BetaBinomialMixtureConfidenceSequence,
    )

    assert interval.method == "beta_binomial_mixture"
    assert interval.confidence_level == 0.95

    assert interval.lower_bound == pytest.approx(
        0.2035481394,
        abs=1e-8,
    )

    assert interval.upper_bound == pytest.approx(
        0.9986252685,
        abs=1e-8,
    )


def test_confidence_sequence_without_observations():
    interval = beta_binomial_mixture_confidence_sequence(0, 0)

    assert interval.lower_bound == 0.0
    assert interval.upper_bound == 1.0


def test_confidence_sequence_when_all_attempts_fail():
    interval = beta_binomial_mixture_confidence_sequence(5, 5)

    assert interval.lower_bound == pytest.approx(
        0.4149675318,
        abs=1e-8,
    )

    assert interval.upper_bound == 1.0


def test_confidence_sequence_when_no_attempts_fail():
    interval = beta_binomial_mixture_confidence_sequence(0, 5)

    assert interval.lower_bound == 0.0

    assert interval.upper_bound == pytest.approx(
        0.5850324682,
        abs=1e-8,
    )


def test_observed_failure_rate_is_inside_confidence_sequence():
    for failure_count in range(6):
        interval = beta_binomial_mixture_confidence_sequence(
            failure_count,
            5,
        )

        observed_rate = failure_count / 5

        assert interval.lower_bound <= observed_rate
        assert observed_rate <= interval.upper_bound


def test_symmetric_prior_produces_symmetric_intervals():
    for failure_count in range(6):
        interval_a = beta_binomial_mixture_confidence_sequence(
            failure_count,
            5,
        )

        interval_b = beta_binomial_mixture_confidence_sequence(
            5 - failure_count,
            5,
        )

        assert interval_a.lower_bound == pytest.approx(
            1.0 - interval_b.upper_bound,
            abs=1e-10,
        )

        assert interval_a.upper_bound == pytest.approx(
            1.0 - interval_b.lower_bound,
            abs=1e-10,
        )


def test_confidence_sequence_has_finite_horizon_coverage():
    """Exhaustively check coverage over all binary paths up to 8 trials."""

    true_probability = 0.3
    horizon = 8
    confidence_level = 0.95

    violation_probability = 0.0

    for observations in product((False, True), repeat=horizon):
        failures = 0
        path_probability = 1.0
        covered_at_all_times = True

        for attempt_count, failed in enumerate(
            observations,
            start=1,
        ):
            if failed:
                failures += 1
                path_probability *= true_probability
            else:
                path_probability *= 1.0 - true_probability

            interval = beta_binomial_mixture_confidence_sequence(
                failures,
                attempt_count,
                confidence_level,
            )

            if not (
                interval.lower_bound
                <= true_probability
                <= interval.upper_bound
            ):
                covered_at_all_times = False

        if not covered_at_all_times:
            violation_probability += path_probability

    assert violation_probability <= 0.05 + 1e-12


@pytest.mark.parametrize(
    (
        "failure_count",
        "attempt_count",
        "confidence_level",
        "prior_alpha",
        "prior_beta",
    ),
    [
        (-1, 5, 0.95, 0.5, 0.5),
        (6, 5, 0.95, 0.5, 0.5),
        (0, -1, 0.95, 0.5, 0.5),
        (True, 5, 0.95, 0.5, 0.5),
        (3, True, 0.95, 0.5, 0.5),
        (3, 5, 0.0, 0.5, 0.5),
        (3, 5, 1.0, 0.5, 0.5),
        (3, 5, float("nan"), 0.5, 0.5),
        (3, 5, 0.95, 0.0, 0.5),
        (3, 5, 0.95, 0.5, float("inf")),
    ],
)
def test_confidence_sequence_rejects_invalid_inputs(
    failure_count,
    attempt_count,
    confidence_level,
    prior_alpha,
    prior_beta,
):
    with pytest.raises(ValueError):
        beta_binomial_mixture_confidence_sequence(
            failure_count,
            attempt_count,
            confidence_level,
            prior_alpha,
            prior_beta,
        )
