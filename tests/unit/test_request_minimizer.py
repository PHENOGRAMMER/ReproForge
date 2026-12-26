from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayReport
from reproforge.core.statistics import wilson_score_interval
from reproforge.minimizers import RequestMinimizer

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def load_sample_workload():
    return load_workload(FIXTURE_PATH)


class ScriptedReplayRunner:
    def __init__(self, outcomes):
        self._outcomes = iter(outcomes)
        self.calls = []

    def replay(self, workload):
        self.calls.append([request.id for request in workload.requests])
        outcome = next(self._outcomes)
        return ReplayReport(
            workload_id=workload.workload_id,
            outcome=outcome,
            attempts=[
                ReplayAttempt(
                    attempt=1,
                    outcome=outcome,
                    started_at=datetime(2024, 1, 1, tzinfo=UTC),
                    duration_seconds=0.0,
                    reason="Scripted test replay",
                )
            ],
        )


class FrequencyReplayRunner:
    """Simulate stable and intermittent failures over five attempts."""

    def __init__(
        self,
        stable_failure_count=5,
        unstable_failure_count=3,
    ):
        self.stable_failure_count = stable_failure_count
        self.unstable_failure_count = unstable_failure_count
        self.calls = []

    def replay(self, workload):
        request_ids = [request.id for request in workload.requests]
        self.calls.append(request_ids)
        required_ids = {"request-arm", "request-trigger"}

        if required_ids.issubset(set(request_ids)):
            failure_count = self.stable_failure_count
        else:
            failure_count = self.unstable_failure_count

        attempts = [
            SimpleNamespace(
                outcome=(
                    ReplayOutcome.FAIL
                    if index < failure_count
                    else ReplayOutcome.PASS
                )
            )
            for index in range(5)
        ]
        overall_outcome = (
            ReplayOutcome.FAIL
            if any(attempt.outcome is ReplayOutcome.FAIL for attempt in attempts)
            else ReplayOutcome.PASS
        )
        return ReplayReport(
            workload_id=workload.workload_id,
            outcome=overall_outcome,
            attempts=[
                ReplayAttempt(
                    attempt=index + 1,
                    outcome=attempt.outcome,
                    started_at=datetime(2024, 1, 1, tzinfo=UTC),
                    duration_seconds=0.0,
                    reason="Frequency test replay",
                )
                for index, attempt in enumerate(attempts)
            ],
        )


def test_minimizer_removes_unnecessary_control_request():
    workload = load_sample_workload()

    report = RequestMinimizer().minimize(workload)

    assert report.original_outcome is ReplayOutcome.FAIL
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.minimized_request_ids == [
        "request-arm",
        "request-trigger",
    ]
    assert report.original_request_count == 3
    assert report.minimized_request_count == 2
    assert report.is_1_minimal is True
    assert report.replay_count > 1
    assert report.original_wilson_interval == wilson_score_interval(
        report.original_failure_count,
        report.original_attempt_count,
        report.wilson_confidence_level,
    )
    assert report.final_wilson_interval == wilson_score_interval(
        report.final_failure_count,
        report.final_attempt_count,
        report.wilson_confidence_level,
    )
    assert all(
        step.wilson_interval
        == wilson_score_interval(
            step.failure_count,
            step.attempt_count,
            report.wilson_confidence_level,
        )
        for step in report.steps
    )


def test_minimizer_preserves_request_order():
    workload = load_sample_workload()

    report = RequestMinimizer().minimize(workload)

    original_order = report.original_request_ids
    minimized_order = report.minimized_request_ids

    assert minimized_order == [
        request_id
        for request_id in original_order
        if request_id in minimized_order
    ]


def test_minimizer_does_not_mutate_original_workload():
    workload = load_sample_workload()
    original_ids = [request.id for request in workload.requests]

    RequestMinimizer().minimize(workload)

    assert [request.id for request in workload.requests] == original_ids


def test_inconclusive_candidate_is_not_accepted():
    workload = load_sample_workload()

    runner = ScriptedReplayRunner(
        [
            ReplayOutcome.FAIL,          # Original workload
            ReplayOutcome.INCONCLUSIVE,  # Candidate: control only
            ReplayOutcome.FAIL,          # Candidate: arm + trigger
            ReplayOutcome.PASS,
            ReplayOutcome.PASS,
            ReplayOutcome.PASS,
            ReplayOutcome.PASS,
        ]
    )

    report = RequestMinimizer(runner).minimize(workload)

    assert report.steps[0].outcome is ReplayOutcome.INCONCLUSIVE
    assert report.steps[0].accepted is False

    assert report.minimized_request_ids == [
        "request-arm",
        "request-trigger",
    ]

    assert report.final_outcome is ReplayOutcome.FAIL


def test_minimizer_does_not_reduce_workload_without_original_failure():
    workload = load_sample_workload()
    runner = ScriptedReplayRunner([ReplayOutcome.PASS])

    report = RequestMinimizer(runner).minimize(workload)

    assert report.status == "not_reproduced"
    assert report.original_replay_report.workload_id == workload.workload_id
    assert report.minimized_request_ids == report.original_request_ids
    assert report.steps == []
    assert report.replay_count == 1
    assert report.final_wilson_interval == report.original_wilson_interval


def test_minimizer_records_wilson_interval_when_policy_rejects_original():
    workload = load_sample_workload()
    workload.minimization.minimum_wilson_lower_bound = 0.6

    report = RequestMinimizer().minimize(workload)

    assert report.status == "not_reproduced"
    assert report.minimum_wilson_lower_bound == 0.6
    assert report.original_wilson_interval.lower_bound < 0.6
    assert report.final_wilson_interval == report.original_wilson_interval


def test_minimizer_rejects_unstable_candidate():
    workload = load_sample_workload()
    workload.execution.repeat_count = 5
    workload.minimization.minimum_failure_count = 4
    workload.minimization.minimum_failure_rate = 0.8
    runner = FrequencyReplayRunner(
        stable_failure_count=5,
        unstable_failure_count=3,
    )

    report = RequestMinimizer(runner).minimize(workload)

    assert report.status == "completed"
    assert report.original_replay_report.workload_id == workload.workload_id
    assert report.original_failure_count == 5
    assert report.original_attempt_count == 5
    assert report.original_failure_rate == 1.0
    unstable_steps = [
        step
        for step in report.steps
        if step.failure_count == 3
    ]
    assert unstable_steps
    assert all(step.outcome is ReplayOutcome.FAIL for step in unstable_steps)
    assert all(step.failure_rate == 0.6 for step in unstable_steps)
    assert all(step.accepted is False for step in unstable_steps)
    assert report.minimized_request_ids == [
        "request-arm",
        "request-trigger",
    ]
    assert report.final_failure_count == 5


def test_minimizer_rejects_candidate_below_failure_count_threshold():
    workload = load_sample_workload()
    workload.execution.repeat_count = 5
    workload.minimization.minimum_failure_count = 4
    workload.minimization.minimum_failure_rate = 0.0

    runner = FrequencyReplayRunner(
        stable_failure_count=5,
        unstable_failure_count=3,
    )

    report = RequestMinimizer(runner).minimize(workload)

    rejected = [
        step for step in report.steps
        if step.failure_count == 3
    ]

    assert rejected
    assert all(step.accepted is False for step in rejected)


def test_minimizer_rejects_candidate_below_failure_rate_threshold():
    workload = load_sample_workload()
    workload.execution.repeat_count = 5
    workload.minimization.minimum_failure_count = 3
    workload.minimization.minimum_failure_rate = 0.8

    runner = FrequencyReplayRunner(
        stable_failure_count=5,
        unstable_failure_count=3,
    )

    report = RequestMinimizer(runner).minimize(workload)

    rejected = [
        step for step in report.steps
        if step.failure_count == 3
    ]

    assert rejected
    assert all(step.failure_rate == 0.6 for step in rejected)
    assert all(step.accepted is False for step in rejected)


def test_minimizer_requires_original_workload_to_meet_stability_policy():
    workload = load_sample_workload()
    workload.execution.repeat_count = 5
    workload.minimization.minimum_failure_count = 4
    workload.minimization.minimum_failure_rate = 0.8

    runner = FrequencyReplayRunner(
        stable_failure_count=3,
        unstable_failure_count=3,
    )

    report = RequestMinimizer(runner).minimize(workload)

    assert report.status == "not_reproduced"
    assert report.original_outcome is ReplayOutcome.FAIL

    assert report.original_failure_count == 3
    assert report.original_attempt_count == 5
    assert report.original_failure_rate == 0.6

    assert report.steps == []
    assert report.replay_count == 1
    assert report.minimized_request_ids == report.original_request_ids


def test_real_minimizer_preserves_stabilizer_against_intermittent_failure():
    workload = load_sample_workload()
    payload = workload.model_dump(mode="python")

    payload["target"]["config"]["intermittent_failure_schedule"] = [
        True,
        False,
        True,
        False,
        True,
    ]

    payload["execution"]["repeat_count"] = 5

    payload["minimization"]["minimum_failure_count"] = 4
    payload["minimization"]["minimum_failure_rate"] = 0.8

    # Insert a request that makes the synthetic failure deterministic.
    payload["requests"].insert(
        1,
        {
            "id": "request-stabilize",
            "input": {"action": "stabilize"},
            "parameters": {},
        },
    )

    workload = WorkloadSpec.model_validate(payload)

    report = RequestMinimizer().minimize(workload)

    # The original workload must reproduce the failure consistently.
    assert report.original_failure_count == 5
    assert report.original_attempt_count == 5
    assert report.original_failure_rate == 1.0

    # Removing the stabilizer exposes the 3/5 intermittent schedule.
    unstable_candidates = [
        step
        for step in report.steps
        if step.failure_count == 3
        and step.attempt_count == 5
    ]

    assert unstable_candidates
    assert all(
        step.failure_rate == 0.6
        and step.accepted is False
        for step in unstable_candidates
    )

    # The stabilizer must survive minimization.
    assert report.minimized_request_ids == [
        "request-arm",
        "request-stabilize",
        "request-trigger",
    ]

    assert "request-control" not in report.minimized_request_ids

    # The final minimized workload must still satisfy the policy.
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.final_failure_count == 5
    assert report.final_attempt_count == 5
    assert report.final_failure_rate == 1.0
    assert report.is_1_minimal is True


def test_real_minimizer_accepts_candidate_at_exact_failure_threshold():
    workload = load_sample_workload()
    payload = workload.model_dump(mode="python")

    payload["target"]["config"]["intermittent_failure_schedule"] = [
        True,
        True,
        True,
        True,
        False,
    ]

    payload["execution"]["repeat_count"] = 5
    payload["minimization"]["minimum_failure_count"] = 4
    payload["minimization"]["minimum_failure_rate"] = 0.8
    payload["minimization"]["wilson_confidence_level"] = 0.95
    payload["minimization"]["minimum_wilson_lower_bound"] = 0.35

    payload["requests"].insert(
        1,
        {
            "id": "request-stabilize",
            "input": {"action": "stabilize"},
            "parameters": {},
        },
    )

    workload = WorkloadSpec.model_validate(payload)

    report = RequestMinimizer().minimize(workload)

    assert report.original_failure_count == 5
    assert report.original_failure_rate == 1.0

    boundary_candidates = [
        step
        for step in report.steps
        if step.failure_count == 4
        and step.attempt_count == 5
    ]

    assert boundary_candidates
    assert any(step.accepted for step in boundary_candidates)

    assert any(
        step.accepted
        and step.wilson_interval.lower_bound >= 0.35
        for step in boundary_candidates
    )

    assert report.final_wilson_interval.lower_bound >= 0.35
    assert report.final_wilson_interval.upper_bound <= 1.0

    assert report.minimized_request_ids == [
        "request-arm",
        "request-trigger",
    ]

    assert report.final_failure_count == 4
    assert report.final_attempt_count == 5
    assert report.final_failure_rate == 0.8
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.is_1_minimal is True


def test_minimizer_rejects_candidate_below_wilson_lower_bound():
    workload = load_sample_workload()
    workload.execution.repeat_count = 5

    # The candidate's 3/5 result meets both existing policy thresholds.
    workload.minimization.minimum_failure_count = 3
    workload.minimization.minimum_failure_rate = 0.6

    # But its 95% Wilson lower bound does not meet 0.35.
    workload.minimization.wilson_confidence_level = 0.95
    workload.minimization.minimum_wilson_lower_bound = 0.35

    runner = FrequencyReplayRunner(
        stable_failure_count=5,
        unstable_failure_count=3,
    )

    report = RequestMinimizer(runner).minimize(workload)

    rejected_candidates = [
        step for step in report.steps
        if step.failure_count == 3
        and step.attempt_count == 5
    ]

    assert rejected_candidates

    for step in rejected_candidates:
        assert step.failure_rate == 0.6
        assert step.wilson_interval.confidence_level == 0.95
        assert step.wilson_interval.lower_bound < 0.35
        assert step.accepted is False

    assert report.original_wilson_interval.lower_bound >= 0.35
    assert report.final_wilson_interval.lower_bound >= 0.35
    assert report.final_failure_count == 5
    assert report.final_failure_rate == 1.0
