"""Tests for the synthetic adapter, failure oracle and replay engine."""

import json
from pathlib import Path

from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def load_workload() -> WorkloadSpec:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return WorkloadSpec.model_validate(payload)


def test_target_failure_is_reproduced() -> None:
    report = ReplayEngine().replay(load_workload())

    assert report.outcome == ReplayOutcome.FAIL
    assert report.reproduced_count == 1
    assert report.attempts[0].exception_type == "SyntheticInferenceError"
    assert "armed synthetic failure" in report.attempts[0].exception_message


def test_failure_requires_the_arming_request() -> None:
    workload = load_workload()
    payload = workload.model_dump()
    payload["requests"] = payload["requests"][1:]
    reduced_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(reduced_workload)

    assert report.outcome == ReplayOutcome.PASS


def test_failure_requires_the_trigger_request() -> None:
    workload = load_workload()
    payload = workload.model_dump()
    payload["requests"][1]["input"]["prompt"] = "control"
    modified_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(modified_workload)

    assert report.outcome == ReplayOutcome.PASS


def test_unrelated_exception_is_inconclusive() -> None:
    workload = load_workload()
    payload = workload.model_dump()
    payload["requests"][1]["input"]["prompt"] = "unrelated-error"
    modified_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(modified_workload)

    assert report.outcome == ReplayOutcome.INCONCLUSIVE
    assert report.attempts[0].exception_type == "RuntimeError"


def test_matching_exception_type_with_wrong_message_is_inconclusive() -> None:
    workload = load_workload()
    payload = workload.model_dump()
    payload["failure_oracle"]["message_contains"] = "different message"
    modified_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(modified_workload)

    assert report.outcome == ReplayOutcome.INCONCLUSIVE
    assert report.attempts[0].exception_type == "SyntheticInferenceError"


def test_repeated_attempts_use_fresh_adapter_state() -> None:
    workload = load_workload()
    payload = workload.model_dump()
    payload["execution"]["repeat_count"] = 3
    repeated_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(repeated_workload)

    assert len(report.attempts) == 3
    assert report.reproduced_count == 3
    assert all(
        attempt.outcome == ReplayOutcome.FAIL
        for attempt in report.attempts
    )


def test_replay_stops_after_target_failure() -> None:
    report = ReplayEngine().replay(load_workload())

    assert report.outcome == ReplayOutcome.FAIL
    assert len(report.attempts[0].outputs) == 1


def test_unknown_adapter_is_inconclusive() -> None:
    workload = load_workload()
    payload = workload.model_dump()
    payload["target"]["adapter"] = "unknown_adapter"
    modified_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(modified_workload)

    assert report.outcome == ReplayOutcome.INCONCLUSIVE
    assert "Unsupported adapter" in report.attempts[0].reason


def test_replay_does_not_mutate_original_workload() -> None:
    workload = load_workload()
    original_payload = workload.model_dump()

    ReplayEngine().replay(workload)

    assert workload.model_dump() == original_payload


def test_replay_follows_intermittent_failure_schedule() -> None:
    workload = load_workload()
    payload = workload.model_dump(mode="python")

    payload["target"]["config"]["intermittent_failure_schedule"] = [
        True,
        False,
        True,
        False,
        True,
    ]
    payload["execution"]["repeat_count"] = 5

    intermittent_workload = WorkloadSpec.model_validate(payload)

    report = ReplayEngine().replay(intermittent_workload)

    assert len(report.attempts) == 5
    assert report.reproduced_count == 3

    assert [attempt.outcome for attempt in report.attempts] == [
        ReplayOutcome.FAIL,
        ReplayOutcome.PASS,
        ReplayOutcome.FAIL,
        ReplayOutcome.PASS,
        ReplayOutcome.FAIL,
    ]

    # The aggregate outcome remains FAIL because three attempts failed.
    assert report.outcome is ReplayOutcome.FAIL


def test_single_attempt_replay_preserves_attempt_number():
    workload = load_workload()
    payload = workload.model_dump(mode="python")

    payload["target"]["config"]["intermittent_failure_schedule"] = [
        True,
        False,
        True,
        False,
        True,
    ]

    payload["execution"]["repeat_count"] = 5

    scheduled_workload = WorkloadSpec.model_validate(payload)

    engine = ReplayEngine()

    attempts = [
        engine.replay_attempt(scheduled_workload, attempt_number)
        for attempt_number in range(1, 6)
    ]

    assert [attempt.attempt for attempt in attempts] == [
        1, 2, 3, 4, 5
    ]

    assert [attempt.outcome for attempt in attempts] == [
        ReplayOutcome.FAIL,
        ReplayOutcome.PASS,
        ReplayOutcome.FAIL,
        ReplayOutcome.PASS,
        ReplayOutcome.FAIL,
    ]
