from pathlib import Path

from reproforge.core.adaptive_replay import AdaptiveReplayPolicy
from reproforge.core.analytics import analyze_experiment
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine
from reproforge.minimizers import RequestMinimizer
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveRequestMinimizer,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def make_workload(
    finish_reason: str | None,
    content: str,
    required_markers: list[str] | None = None,
) -> WorkloadSpec:
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")
    request = payload["requests"][2]
    payload["requests"] = [request]
    request_id = request["id"]
    target_config = payload["target"]["config"]
    target_config["response_overrides"] = {
        request_id: content,
    }

    if finish_reason is not None:
        target_config["finish_reason_overrides"] = {
            request_id: finish_reason,
        }

    payload["failure_oracle"] = {
        "kind": "completion_integrity",
        "request_id": request_id,
        "required_markers": required_markers or [],
    }
    return WorkloadSpec.model_validate(payload)


def make_multi_request_workload() -> WorkloadSpec:
    workload = make_workload(
        finish_reason="length",
        content='{"status":"complete"}',
    ).model_dump(mode="python")
    unrelated_request = load_workload(FIXTURE_PATH).requests[0]
    workload["requests"].insert(
        0,
        unrelated_request.model_dump(mode="python"),
    )
    return WorkloadSpec.model_validate(workload)


def test_valid_json_with_truncation_finish_reason_fails() -> None:
    workload = make_workload(
        finish_reason="length",
        content='{"status":"complete"}',
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.FAIL
    assert "truncation" in report.attempts[0].reason


def test_accepted_finish_reason_with_required_marker_passes() -> None:
    workload = make_workload(
        finish_reason="stop",
        content='{"status":"complete"} <END>',
        required_markers=["<END>"],
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.PASS


def test_missing_finish_reason_is_inconclusive() -> None:
    workload = make_workload(
        finish_reason=None,
        content='{"status":"complete"}',
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.INCONCLUSIVE
    assert "did not include a finish_reason" in report.attempts[0].reason


def test_completion_target_response_is_included_in_analytics() -> None:
    workload = make_workload(
        finish_reason="stop",
        content="Answer <END>",
        required_markers=["<END>"],
    )
    replay = ReplayEngine().replay(workload)

    analytics = analyze_experiment(workload, replay, warmup_count=0)

    assert analytics.response is not None
    assert analytics.response.observed_response_count == 1
    assert analytics.response.distinct_response_count == 1


def test_request_minimizer_preserves_completion_target() -> None:
    workload = make_multi_request_workload()

    report = RequestMinimizer().minimize(workload)

    assert report.minimized_request_ids == ["request-control"]


def test_adaptive_minimizer_preserves_completion_target() -> None:
    workload = make_multi_request_workload()
    policy = AdaptiveReplayPolicy(
        target_failure_rate=0.50,
        confidence_level=0.95,
        minimum_attempts=5,
        maximum_attempts=100,
    )

    report = AdaptiveRequestMinimizer().minimize(workload, policy)

    assert report.minimized_request_ids == ["request-control"]


def test_analytics_includes_completion_integrity_response():
    workload = make_workload(
        finish_reason="length",
        content='{"status":"partial"}',
    )

    replay = ReplayEngine().replay(workload)

    analytics = analyze_experiment(
        workload,
        replay,
        warmup_count=0,
    )

    assert analytics.response is not None
    assert analytics.response.request_id == (
        workload.failure_oracle.request_id
    )
    assert analytics.response.observed_response_count == (
        workload.execution.repeat_count
    )
    assert analytics.response.distinct_response_count == 1
