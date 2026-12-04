
import pytest

from reproforge.core.statistics import (
    WilsonScoreInterval,
    wilson_score_interval,
)


def test_wilson_interval_for_four_failures_in_five_attempts():
    interval = wilson_score_interval(4, 5, 0.95)

    assert isinstance(interval, WilsonScoreInterval)
    assert interval.confidence_level == 0.95

    assert interval.lower_bound == pytest.approx(
        0.3755346298,
        abs=1e-8,
    )

    assert interval.upper_bound == pytest.approx(
        0.9637758914,
        abs=1e-8,
    )


def test_wilson_interval_for_eighty_failures_in_one_hundred():
    interval = wilson_score_interval(80, 100, 0.95)

    assert interval.lower_bound == pytest.approx(
        0.7111708344,
        abs=1e-8,
    )

    assert interval.upper_bound == pytest.approx(
        0.8666330667,
        abs=1e-8,
    )


def test_wilson_interval_when_all_attempts_fail():
    interval = wilson_score_interval(5, 5)

    assert interval.lower_bound == pytest.approx(
        0.5655175352,
        abs=1e-8,
    )

    assert interval.upper_bound == 1.0


def test_wilson_interval_when_no_attempts_fail():
    interval = wilson_score_interval(0, 5)

    assert interval.lower_bound == 0.0

    assert interval.upper_bound == pytest.approx(
        0.4344824648,
        abs=1e-8,
    )


def test_wilson_interval_for_one_attempt():
    interval = wilson_score_interval(1, 1)

    assert 0.0 < interval.lower_bound < 1.0
    assert interval.upper_bound == 1.0


@pytest.mark.parametrize(
    ("failure_count", "attempt_count", "confidence_level"),
    [
        (-1, 5, 0.95),
        (6, 5, 0.95),
        (3, 0, 0.95),
        (3, 5, 0.0),
        (3, 5, 1.0),
        (3, 5, float("nan")),
        (True, 5, 0.95),
        (3, True, 0.95),
    ],
)
def test_wilson_interval_rejects_invalid_inputs(
    failure_count,
    attempt_count,
    confidence_level,
):
    with pytest.raises(ValueError):
        wilson_score_interval(
            failure_count,
            attempt_count,
            confidence_level,
        )
