
"""Tests for adaptive request minimization."""

from pathlib import Path

import pytest

from reproforge.core.adaptive_replay import AdaptiveReplayPolicy
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveRequestMinimizer,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def load_sample_workload() -> WorkloadSpec:
    return load_workload(FIXTURE_PATH)


def test_adaptive_minimizer_reduces_stable_synthetic_workload():
    workload = load_sample_workload()

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        confidence_level=0.95,
        minimum_attempts=5,
        maximum_attempts=100,
    )

    report = AdaptiveRequestMinimizer().minimize(
        workload,
        policy,
    )

    assert report.status == "completed"

    assert report.original_outcome is ReplayOutcome.FAIL
    assert report.final_outcome is ReplayOutcome.FAIL

    assert report.original_request_ids == [
        "request-arm",
        "request-trigger",
        "request-control",
    ]

    assert report.minimized_request_ids == [
        "request-arm",
        "request-trigger",
    ]

    assert report.original_adaptive_report.decision == "accepted"
    assert report.final_adaptive_report.decision == "accepted"

    assert report.is_1_minimal is True

    assert report.candidate_evaluation_count == (
        len(report.steps) + 1
    )

    assert [
        step.candidate_index
        for step in report.steps
    ] == list(range(2, report.next_candidate_index))

    assert report.next_candidate_index == (
        report.candidate_evaluation_count + 1
    )

    assert report.replay_count == (
        report.original_adaptive_report.replay_count
        + sum(
            step.adaptive_report.replay_count
            for step in report.steps
        )
    )

    assert all(
        step.accepted
        == (step.adaptive_report.decision == "accepted")
        for step in report.steps
    )


def test_adaptive_minimizer_does_not_mutate_original_workload():
    workload = load_sample_workload()
    original_payload = workload.model_dump(mode="python")

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        minimum_attempts=5,
        maximum_attempts=100,
    )

    AdaptiveRequestMinimizer().minimize(workload, policy)

    assert workload.model_dump(mode="python") == original_payload


def test_adaptive_minimizer_preserves_stricter_workload_policy():
    workload = load_sample_workload()

    workload.minimization.minimum_failure_count = 2
    workload.minimization.minimum_failure_rate = 0.40

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.20,
        minimum_failure_count=1,
        minimum_attempts=5,
        maximum_attempts=100,
    )

    report = AdaptiveRequestMinimizer().minimize(
        workload,
        policy,
    )

    assert report.policy.minimum_failure_count == 2
    assert report.policy.target_failure_rate == 0.40
    assert report.status == "completed"


def test_adaptive_minimizer_rejects_fixed_wilson_policy_combination():
    workload = load_sample_workload()

    workload.minimization.minimum_wilson_lower_bound = 0.35

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        minimum_attempts=5,
        maximum_attempts=100,
    )

    with pytest.raises(
        ValueError,
        match="cannot be combined with adaptive mode",
    ):
        AdaptiveRequestMinimizer().minimize(
            workload,
            policy,
        )


def test_adaptive_minimizer_does_not_reduce_unresolved_original():
    workload = load_sample_workload()

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        confidence_level=0.95,
        minimum_attempts=5,
        maximum_attempts=5,
    )

    report = AdaptiveRequestMinimizer().minimize(
        workload,
        policy,
    )

    assert report.status == "not_reproduced"
    assert report.original_adaptive_report.decision == "unresolved"

    assert report.steps == []
    assert report.candidate_evaluation_count == 1
    assert report.next_candidate_index == 2

    assert report.minimized_request_ids == report.original_request_ids
    assert report.is_1_minimal is False


def test_adaptive_minimizer_marks_single_request_result_1_minimal():
    workload = load_sample_workload()
    payload = workload.model_dump(mode="python")
    payload["requests"] = [
        {
            "id": "request-control",
            "input": {"action": "infer", "prompt": "control"},
            "parameters": {},
        },
        {
            "id": "request-trigger",
            "input": {"action": "infer", "prompt": "trigger"},
            "parameters": {},
        },
    ]
    payload["failure_oracle"] = {
        "kind": "response_signature",
        "request_id": "request-trigger",
        "match": "contains",
        "value": "synthetic response: trigger",
    }
    workload = WorkloadSpec.model_validate(payload)
    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        confidence_level=0.95,
        minimum_attempts=5,
        maximum_attempts=100,
    )

    report = AdaptiveRequestMinimizer().minimize(
        workload,
        policy,
    )

    assert report.status == "completed"
    assert report.minimized_request_ids == ["request-trigger"]
    assert report.minimized_request_count == 1
    assert report.is_1_minimal is True
    assert report.reason == (
        "Adaptive minimization reached the minimum valid "
        "workload size of one request. Removing that request "
        "would produce an invalid empty workload."
    )
