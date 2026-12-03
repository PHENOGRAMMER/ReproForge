from datetime import UTC, datetime
from pathlib import Path

import pytest

from reproforge.core.analytics import analyze_experiment
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayReport

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def make_response_workload():
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")
    payload["failure_oracle"] = {
        "kind": "response_expectation",
        "request_id": "request-control",
        "match": "equals",
        "value": "expected",
    }
    return WorkloadSpec.model_validate(payload)


def make_attempt(number, outcome, duration, content, usage):
    outputs = []

    if content is not None or usage is not None:
        output = {"request_id": "request-control"}

        if content is not None:
            output["content"] = content

        if usage is not None:
            output["usage"] = usage

        outputs.append(output)

    return ReplayAttempt(
        attempt=number,
        outcome=outcome,
        started_at=datetime(2026, 11, 30, 10, 0, number, tzinfo=UTC),
        duration_seconds=duration,
        outputs=outputs,
        reason="Test evidence.",
    )


def test_analytics_calculates_outcomes_latency_responses_and_tokens():
    workload = make_response_workload()

    attempts = [
        make_attempt(
            1,
            ReplayOutcome.PASS,
            1.0,
            "alpha",
            {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        ),
        make_attempt(
            2,
            ReplayOutcome.FAIL,
            2.0,
            "alpha",
            {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
        ),
        make_attempt(
            3,
            ReplayOutcome.INCONCLUSIVE,
            3.0,
            "beta",
            {"prompt_tokens": 6, "completion_tokens": 7, "total_tokens": 13},
        ),
    ]

    replay = ReplayReport(
        workload_id=workload.workload_id,
        outcome=ReplayOutcome.FAIL,
        attempts=attempts,
    )

    report = analyze_experiment(workload, replay)

    assert report.attempt_count == 3
    assert report.pass_count == 1
    assert report.fail_count == 1
    assert report.inconclusive_count == 1

    assert report.pass_rate == pytest.approx(1 / 3)
    assert report.failure_rate == pytest.approx(1 / 3)
    assert report.inconclusive_rate == pytest.approx(1 / 3)

    assert report.replay_latency is not None
    assert report.replay_latency.sample_count == 3
    assert report.replay_latency.mean_seconds == pytest.approx(2.0)
    assert report.replay_latency.median_seconds == pytest.approx(2.0)
    assert report.replay_latency.min_seconds == pytest.approx(1.0)
    assert report.replay_latency.max_seconds == pytest.approx(3.0)
    assert report.replay_latency.p95_seconds == pytest.approx(3.0)

    assert report.first_attempt_latency_seconds == pytest.approx(1.0)
    assert report.subsequent_attempt_latency is not None
    assert report.subsequent_attempt_latency.mean_seconds == pytest.approx(2.5)

    assert report.response is not None
    assert report.response.observed_response_count == 3
    assert report.response.missing_response_count == 0
    assert report.response.distinct_response_count == 2
    assert report.response.duplicate_observation_rate == pytest.approx(1 / 3)
    assert report.response.dominant_response_share == pytest.approx(2 / 3)
    assert report.response.first_response_match_rate == pytest.approx(2 / 3)

    assert report.token_usage.attempts_with_usage == 3
    assert report.token_usage.total_prompt_tokens == 12
    assert report.token_usage.total_completion_tokens == 15
    assert report.token_usage.total_tokens == 27
    assert (
        report.token_usage.mean_total_tokens_per_measured_attempt
        == pytest.approx(9.0)
    )


def test_analytics_counts_missing_target_responses():
    workload = make_response_workload()

    replay = ReplayReport(
        workload_id=workload.workload_id,
        outcome=ReplayOutcome.INCONCLUSIVE,
        attempts=[
            make_attempt(
                1,
                ReplayOutcome.INCONCLUSIVE,
                1.5,
                None,
                None,
            )
        ],
    )

    report = analyze_experiment(workload, replay)

    assert report.response is not None
    assert report.response.observed_response_count == 0
    assert report.response.missing_response_count == 1
    assert report.response.distinct_response_count == 0
    assert report.response.dominant_response_share is None


def test_analytics_omits_response_metrics_for_exception_oracle():
    workload = load_workload(FIXTURE_PATH)

    replay = ReplayReport(
        workload_id=workload.workload_id,
        outcome=ReplayOutcome.PASS,
        attempts=[
            make_attempt(
                1,
                ReplayOutcome.PASS,
                2.0,
                "not a targeted response",
                None,
            )
        ],
    )

    report = analyze_experiment(workload, replay)

    assert report.response is None


def test_analytics_rejects_mismatched_workload_ids():
    workload = make_response_workload()

    replay = ReplayReport(
        workload_id="different-workload",
        outcome=ReplayOutcome.PASS,
        attempts=[],
    )

    with pytest.raises(ValueError, match="does not match"):
        analyze_experiment(workload, replay)


def test_analytics_separates_warmup_and_measured_statistics():
    workload = make_response_workload()

    attempts = [
        make_attempt(
            1,
            ReplayOutcome.PASS,
            1.0,
            "warmup-response",
            {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        ),
        make_attempt(
            2,
            ReplayOutcome.PASS,
            1.2,
            "warmup-response",
            {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
        ),
        make_attempt(
            3,
            ReplayOutcome.PASS,
            3.0,
            "measured-response-a",
            {"prompt_tokens": 2, "completion_tokens": 6, "total_tokens": 8},
        ),
        make_attempt(
            4,
            ReplayOutcome.PASS,
            3.2,
            "measured-response-b",
            {"prompt_tokens": 2, "completion_tokens": 8, "total_tokens": 10},
        ),
    ]

    replay = ReplayReport(
        workload_id=workload.workload_id,
        outcome=ReplayOutcome.PASS,
        attempts=attempts,
    )

    report = analyze_experiment(
        workload,
        replay,
        warmup_count=2,
    )

    assert report.attempt_count == 4
    assert report.warmup_count == 2

    assert report.replay_latency is not None
    assert report.replay_latency.sample_count == 4

    assert report.warmup_latency is not None
    assert report.warmup_latency.sample_count == 2
    assert report.warmup_latency.mean_seconds == pytest.approx(1.1)

    assert report.measured_latency is not None
    assert report.measured_latency.sample_count == 2
    assert report.measured_latency.mean_seconds == pytest.approx(3.1)

    assert report.response is not None
    assert report.response.distinct_response_count == 3

    assert report.warmup_response is not None
    assert report.warmup_response.distinct_response_count == 1

    assert report.measured_response is not None
    assert report.measured_response.observed_response_count == 2
    assert report.measured_response.distinct_response_count == 2

    assert report.token_usage.attempt_count == 4
    assert report.warmup_token_usage.attempt_count == 2
    assert report.measured_token_usage.attempt_count == 2

    assert (
        report.measured_token_usage.mean_completion_tokens_per_measured_attempt
        == pytest.approx(7.0)
    )