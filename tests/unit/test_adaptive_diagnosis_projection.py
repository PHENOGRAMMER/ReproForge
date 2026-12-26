"""Tests for adaptive replay evidence projection."""

from pathlib import Path

import pytest

from reproforge.core.adaptive_replay import (
    AdaptiveReplayEngine,
    AdaptiveReplayPolicy,
)
from reproforge.core.diagnostics import diagnose_failure
from reproforge.core.loader import load_workload
from reproforge.core.oracle import ReplayOutcome

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_adaptive_report_projects_original_attempt_evidence():
    workload = load_workload(FIXTURE_PATH)

    adaptive_report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=AdaptiveReplayPolicy(
            target_failure_rate=0.1,
            confidence_level=0.95,
            minimum_attempts=2,
            maximum_attempts=5,
            minimum_failure_count=1,
        ),
    )

    replay_report = adaptive_report.to_replay_report()

    assert replay_report.workload_id == adaptive_report.workload_id
    assert replay_report.attempts == adaptive_report.attempts
    assert len(replay_report.attempts) == adaptive_report.replay_count

    if any(
        attempt.outcome is ReplayOutcome.FAIL
        for attempt in adaptive_report.attempts
    ):
        assert replay_report.outcome is ReplayOutcome.FAIL
    elif any(
        attempt.outcome is ReplayOutcome.INCONCLUSIVE
        for attempt in adaptive_report.attempts
    ):
        assert replay_report.outcome is ReplayOutcome.INCONCLUSIVE
    else:
        assert replay_report.outcome is ReplayOutcome.PASS


def test_adaptive_report_can_be_used_for_failure_diagnosis():
    workload = load_workload(FIXTURE_PATH)

    adaptive_report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=AdaptiveReplayPolicy(
            target_failure_rate=0.1,
            confidence_level=0.95,
            minimum_attempts=2,
            maximum_attempts=5,
            minimum_failure_count=1,
        ),
    )

    replay_report = adaptive_report.to_replay_report()
    diagnosis = diagnose_failure(workload, replay_report)

    assert diagnosis.workload_id == workload.workload_id
    assert diagnosis.diagnosis_status == "completed"
    assert any(
        observation.code == "declared_exception_observed"
        for observation in diagnosis.observations
    )


def test_adaptive_report_rejects_inconsistent_replay_count():
    workload = load_workload(FIXTURE_PATH)

    adaptive_report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=AdaptiveReplayPolicy(
            target_failure_rate=0.1,
            minimum_attempts=2,
            maximum_attempts=5,
        ),
    )

    adaptive_report.replay_count += 1

    with pytest.raises(
        ValueError,
        match="replay count is inconsistent",
    ):
        adaptive_report.to_replay_report()


def test_adaptive_report_rejects_empty_attempts():
    workload = load_workload(FIXTURE_PATH)

    adaptive_report = AdaptiveReplayEngine().replay(
        workload,
        candidate_index=1,
        policy=AdaptiveReplayPolicy(
            target_failure_rate=0.1,
            minimum_attempts=2,
            maximum_attempts=5,
        ),
    )

    adaptive_report.attempts = []

    with pytest.raises(
        ValueError,
        match="at least one attempt",
    ):
        adaptive_report.to_replay_report()