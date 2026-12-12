from pathlib import Path

from reproforge.core.adaptive_replay import AdaptiveReplayPolicy
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.minimizers import RequestMinimizer
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveRequestMinimizer,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def make_completion_workload() -> WorkloadSpec:
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")

    # Keep one harmless setup request and the completion target.
    # The original fixture's trigger request would raise an exception.
    payload["requests"] = [
        payload["requests"][0],
        payload["requests"][2],
    ]

    target_id = "request-control"

    payload["target"]["config"]["finish_reason_overrides"] = {
        target_id: "length",
    }

    payload["failure_oracle"] = {
        "kind": "completion_integrity",
        "request_id": target_id,
    }

    return WorkloadSpec.model_validate(payload)


def test_fixed_minimizer_preserves_completion_target():
    workload = make_completion_workload()

    report = RequestMinimizer().minimize(workload)

    assert report.status == "completed"
    assert report.original_outcome is ReplayOutcome.FAIL
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.minimized_request_ids == ["request-control"]
    assert report.minimized_workload.failure_oracle.request_id == (
        "request-control"
    )
    assert report.is_1_minimal is True


def test_adaptive_minimizer_preserves_completion_target():
    workload = make_completion_workload()

    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        confidence_level=0.95,
        minimum_attempts=5,
        maximum_attempts=15,
    )

    report = AdaptiveRequestMinimizer().minimize(
        workload,
        policy,
    )

    assert report.status == "completed"
    assert report.original_outcome is ReplayOutcome.FAIL
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.minimized_request_ids == ["request-control"]
    assert report.minimized_workload.failure_oracle.request_id == (
        "request-control"
    )
    assert report.is_1_minimal is True
