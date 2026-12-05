
"""Tests for adaptive replay and candidate-level error allocation."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from reproforge.core.adaptive_replay import (
    AdaptiveReplayEngine,
    AdaptiveReplayPolicy,
    allocate_candidate_alpha,
)
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def load_sample_workload():
    return load_workload(FIXTURE_PATH)


class ScriptedAttemptRunner:
    """Return predetermined outcomes for numbered replay attempts."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def replay_attempt(self, workload, attempt_number):
        self.calls.append(attempt_number)

        if attempt_number > len(self.outcomes):
            raise AssertionError(
                "Adaptive replay exceeded scripted outcomes."
            )

        return ReplayAttempt(
            attempt=attempt_number,
            outcome=self.outcomes[attempt_number - 1],
            started_at=datetime.now(UTC),
            duration_seconds=0.001,
            outputs=[],
            reason="Scripted test outcome.",
        )


class IncorrectAttemptNumberRunner:
    """Return an incorrect attempt number to test API validation."""

    def replay_attempt(self, workload, attempt_number):
        return ReplayAttempt(
            attempt=attempt_number + 1,
            outcome=ReplayOutcome.FAIL,
            started_at=datetime.now(UTC),
            duration_seconds=0.001,
            outputs=[],
            reason="Incorrect attempt number.",
        )


def test_candidate_alpha_spending_is_summable():
    confidence_level = 0.95
    alpha = 1.0 - confidence_level

    first = allocate_candidate_alpha(confidence_level, 1)
    second = allocate_candidate_alpha(confidence_level, 2)

    assert first == pytest.approx(0.025)
    assert second == pytest.approx(alpha / 6)

    allocated = sum(
        allocate_candidate_alpha(confidence_level, index)
        for index in range(1, 101)
    )

    assert allocated == pytest.approx(
        alpha * 100 / 101
    )
    assert allocated < alpha


def test_adaptive_replay_accepts_when_lower_bound_reaches_target():
    workload = load_sample_workload()

    runner = ScriptedAttemptRunner(
        [ReplayOutcome.FAIL] * 10
    )

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.05,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=10,
    )

    report = AdaptiveReplayEngine(runner).replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "accepted"
    assert report.replay_count == 3
    assert report.observation_count == 3
    assert report.failure_count == 3
    assert report.observed_failure_rate == 1.0

    assert (
        report.confidence_sequence.lower_bound
        >= policy.target_failure_rate
    )

    assert runner.calls == [1, 2, 3]


def test_adaptive_replay_rejects_when_upper_bound_is_below_target():
    workload = load_sample_workload()

    runner = ScriptedAttemptRunner(
        [ReplayOutcome.PASS] * 10
    )

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.9,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=10,
    )

    report = AdaptiveReplayEngine(runner).replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "rejected"
    assert report.replay_count == 3
    assert report.failure_count == 0
    assert report.observed_failure_rate == 0.0

    assert (
        report.confidence_sequence.upper_bound
        < policy.target_failure_rate
    )


def test_adaptive_replay_returns_unresolved_at_maximum_budget():
    workload = load_sample_workload()

    runner = ScriptedAttemptRunner(
        [
            ReplayOutcome.FAIL,
            ReplayOutcome.PASS,
            ReplayOutcome.FAIL,
            ReplayOutcome.PASS,
            ReplayOutcome.FAIL,
        ]
    )

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.5,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=5,
    )

    report = AdaptiveReplayEngine(runner).replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "unresolved"
    assert report.replay_count == 5
    assert report.observation_count == 5
    assert report.failure_count == 3
    assert report.observed_failure_rate == 0.6
    assert runner.calls == [1, 2, 3, 4, 5]


def test_inconclusive_attempt_is_not_counted_as_pass_or_failure():
    workload = load_sample_workload()

    runner = ScriptedAttemptRunner(
        [
            ReplayOutcome.FAIL,
            ReplayOutcome.INCONCLUSIVE,
            ReplayOutcome.PASS,
        ]
    )

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.5,
        minimum_attempts=2,
        maximum_attempts=5,
    )

    report = AdaptiveReplayEngine(runner).replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "inconclusive"
    assert report.replay_count == 2
    assert report.observation_count == 1
    assert report.failure_count == 1
    assert report.inconclusive_count == 1

    assert report.confidence_sequence.observation_count == 1
    assert runner.calls == [1, 2]


def test_adaptive_replay_uses_candidate_specific_confidence_level():
    workload = load_sample_workload()

    runner = ScriptedAttemptRunner(
        [ReplayOutcome.FAIL] * 5
    )

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.05,
        minimum_attempts=3,
        maximum_attempts=5,
    )

    report = AdaptiveReplayEngine(runner).replay(
        workload,
        candidate_index=2,
        policy=policy,
    )

    expected_alpha = allocate_candidate_alpha(0.95, 2)

    assert report.candidate_alpha == pytest.approx(expected_alpha)
    assert report.candidate_confidence_level == pytest.approx(
        1.0 - expected_alpha
    )

    assert (
        report.confidence_sequence.confidence_level
        == report.candidate_confidence_level
    )


def test_adaptive_replay_rejects_incorrect_attempt_number():
    workload = load_sample_workload()

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.5,
        minimum_attempts=2,
        maximum_attempts=3,
    )

    engine = AdaptiveReplayEngine(
        IncorrectAttemptNumberRunner()
    )

    with pytest.raises(
        RuntimeError,
        match="unexpected attempt number",
    ):
        engine.replay(
            workload,
            candidate_index=1,
            policy=policy,
        )


@pytest.mark.parametrize(
    ("confidence_level", "candidate_index"),
    [
        (0.0, 1),
        (1.0, 1),
        (float("nan"), 1),
        (0.95, 0),
        (0.95, -1),
        (0.95, True),
    ],
)
def test_candidate_alpha_rejects_invalid_inputs(
    confidence_level,
    candidate_index,
):
    with pytest.raises(ValueError):
        allocate_candidate_alpha(
            confidence_level,
            candidate_index,
        )


def test_adaptive_policy_rejects_invalid_attempt_budget():
    with pytest.raises(ValueError):
        AdaptiveReplayPolicy(
            target_failure_rate=0.8,
            minimum_attempts=10,
            maximum_attempts=5,
        )


def make_scheduled_workload(schedule):
    """Build a real synthetic workload with a deterministic failure schedule."""

    payload = load_sample_workload().model_dump(mode="python")

    payload["target"]["config"]["intermittent_failure_schedule"] = schedule
    payload["execution"]["repeat_count"] = len(schedule)

    return WorkloadSpec.model_validate(payload)


def test_real_engine_adaptively_accepts_stable_synthetic_failure():
    workload = make_scheduled_workload([True] * 10)

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.05,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=10,
    )

    report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "accepted"
    assert report.replay_count == 3
    assert report.observation_count == 3
    assert report.failure_count == 3
    assert report.observed_failure_rate == 1.0

    assert [attempt.attempt for attempt in report.attempts] == [
        1, 2, 3
    ]

    assert all(
        attempt.outcome is ReplayOutcome.FAIL
        for attempt in report.attempts
    )

    assert (
        report.confidence_sequence.lower_bound
        >= policy.target_failure_rate
    )


def test_real_engine_adaptively_rejects_non_failing_synthetic_workload():
    workload = make_scheduled_workload([False] * 10)

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.90,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=10,
    )

    report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "rejected"
    assert report.replay_count == 3
    assert report.observation_count == 3
    assert report.failure_count == 0
    assert report.observed_failure_rate == 0.0

    assert all(
        attempt.outcome is ReplayOutcome.PASS
        for attempt in report.attempts
    )

    assert (
        report.confidence_sequence.upper_bound
        < policy.target_failure_rate
    )


def test_real_engine_stops_at_budget_for_ambiguous_synthetic_failure():
    workload = make_scheduled_workload(
        [True, False, True, False, True]
    )

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=5,
    )

    report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "unresolved"
    assert report.replay_count == 5
    assert report.observation_count == 5
    assert report.failure_count == 3
    assert report.observed_failure_rate == 0.6

    assert [attempt.attempt for attempt in report.attempts] == [
        1, 2, 3, 4, 5
    ]

    assert [attempt.outcome for attempt in report.attempts] == [
        ReplayOutcome.FAIL,
        ReplayOutcome.PASS,
        ReplayOutcome.FAIL,
        ReplayOutcome.PASS,
        ReplayOutcome.FAIL,
    ]

    assert (
        report.confidence_sequence.lower_bound
        <= policy.target_failure_rate
        <= report.confidence_sequence.upper_bound
    )


def test_adaptive_replay_waits_for_minimum_failure_count():
    workload = load_sample_workload()
    runner = ScriptedAttemptRunner([ReplayOutcome.FAIL] * 10)
    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.05,
        confidence_level=0.95,
        minimum_attempts=3,
        maximum_attempts=10,
        minimum_failure_count=4,
    )
    report = AdaptiveReplayEngine(runner).replay(
        workload,
        candidate_index=1,
        policy=policy,
    )

    assert report.decision == "accepted"
    assert report.replay_count == 4
    assert report.failure_count == 4
    assert report.observation_count == 4
    assert (
        report.confidence_sequence.lower_bound
        >= policy.target_failure_rate
    )


def test_adaptive_policy_rejects_failure_count_above_budget():
    with pytest.raises(ValueError):
        AdaptiveReplayPolicy(
            target_failure_rate=0.8,
            minimum_attempts=3,
            maximum_attempts=5,
            minimum_failure_count=6,
        )
