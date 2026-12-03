import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from reproforge.cli import main
from reproforge.core.analytics import analyze_experiment
from reproforge.core.comparison import (
    compare_analysis_reports,
    load_analysis_report,
)
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayReport

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def make_analysis_report(
    workload_id: str,
    seed: int,
    content: str,
    duration: float,
    completion_tokens: int,
) -> dict:
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")

    payload["workload_id"] = workload_id
    payload["target"] = {
        "adapter": "openai_compatible",
        "config": {
            "base_url": "http://localhost:1234/v1",
            "model": "qwen3-4b-instruct-2507",
        },
    }
    payload["execution"]["seed"] = seed
    payload["failure_oracle"] = {
        "kind": "response_expectation",
        "request_id": "request-control",
        "match": "equals",
        "value": content,
    }

    workload = WorkloadSpec.model_validate(payload)

    attempt = ReplayAttempt(
        attempt=1,
        outcome=ReplayOutcome.PASS,
        started_at=datetime(2026, 11, 30, tzinfo=UTC),
        duration_seconds=duration,
        outputs=[
            {
                "request_id": "request-control",
                "model": "qwen3-4b-instruct-2507",
                "content": content,
                "usage": {
                    "prompt_tokens": 23,
                    "completion_tokens": completion_tokens,
                    "total_tokens": 23 + completion_tokens,
                },
            }
        ],
        reason="Test response matched.",
    )

    replay = ReplayReport(
        workload_id=workload_id,
        outcome=ReplayOutcome.PASS,
        attempts=[attempt],
    )

    analytics = analyze_experiment(workload, replay)

    return {
        "replay_report": replay.model_dump(mode="json"),
        "analytics": analytics.model_dump(mode="json"),
    }


def test_comparison_detects_seed_and_response_differences():
    report_a = make_analysis_report(
        "seed-42",
        42,
        "Response generated with seed 42.",
        3.7,
        34,
    )
    report_b = make_analysis_report(
        "seed-123",
        123,
        "Response generated with seed 123.",
        3.8,
        36,
    )

    comparison = compare_analysis_reports(report_a, report_b)

    assert comparison["comparability"]["same_backend"] is True
    assert comparison["comparability"]["same_model"] is True
    assert comparison["comparability"]["same_input"] is True
    assert comparison["comparability"]["same_sampling_parameters"] is True
    assert comparison["comparability"]["same_seed"] is False

    assert comparison["comparability"]["differences"]["seed"] == {
        "left": 42,
        "right": 123,
    }

    response = comparison["response_comparison"]

    assert response["left_distinct_response_count"] == 1
    assert response["right_distinct_response_count"] == 1
    assert response["shared_exact_response_count"] == 0
    assert response["response_variant_jaccard_similarity"] == 0.0
    assert response["exact_response_sets_identical"] is False

    assert comparison["metric_comparison"]["mean_latency_seconds"][
        "absolute_change"
    ] == pytest.approx(0.1)


def test_comparison_detects_shared_exact_response():
    report_a = make_analysis_report(
        "repeat-a",
        42,
        "Identical response",
        3.0,
        20,
    )
    report_b = make_analysis_report(
        "repeat-b",
        123,
        "Identical response",
        3.2,
        20,
    )

    comparison = compare_analysis_reports(report_a, report_b)

    response = comparison["response_comparison"]

    assert response["shared_exact_response_count"] == 1
    assert response["response_variant_jaccard_similarity"] == 1.0
    assert response["exact_response_sets_identical"] is True


def test_comparison_detects_sampling_parameter_difference():
    report_a = make_analysis_report(
        "temperature-a",
        42,
        "Response A",
        3.0,
        20,
    )
    report_b = make_analysis_report(
        "temperature-b",
        42,
        "Response B",
        3.2,
        20,
    )

    report_a["analytics"]["configuration"]["request_parameters"] = {
        "temperature": 0.0,
        "max_tokens": 64,
    }
    report_b["analytics"]["configuration"]["request_parameters"] = {
        "temperature": 0.8,
        "max_tokens": 64,
    }

    comparison = compare_analysis_reports(report_a, report_b)

    assert comparison["comparability"]["same_sampling_parameters"] is False
    assert "request_parameters" in comparison["comparability"]["differences"]


def test_comparison_rejects_report_without_configuration(tmp_path):
    path = tmp_path / "old-report.json"
    path.write_text(
        json.dumps(
            {
                "replay_report": {},
                "analytics": {"workload_id": "old-report"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no experiment configuration"):
        load_analysis_report(path)


def test_compare_cli_writes_comparison_report(tmp_path, capsys):
    report_a = make_analysis_report(
        "cli-a",
        42,
        "Response A",
        3.0,
        20,
    )
    report_b = make_analysis_report(
        "cli-b",
        123,
        "Response B",
        3.5,
        25,
    )

    path_a = tmp_path / "experiment-a.json"
    path_b = tmp_path / "experiment-b.json"
    output_path = tmp_path / "comparison.json"

    path_a.write_text(json.dumps(report_a), encoding="utf-8")
    path_b.write_text(json.dumps(report_b), encoding="utf-8")

    exit_code = main(
        [
            "compare",
            str(path_a),
            str(path_b),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert stdout_report == saved_report
    assert saved_report["comparability"]["same_seed"] is False
    assert saved_report["response_comparison"][
        "exact_response_sets_identical"
    ] is False


def test_comparison_separates_warmup_and_measured_statistics():
    report_a = make_analysis_report(
        "measured-a",
        42,
        "Response A",
        3.0,
        20,
    )
    report_b = make_analysis_report(
        "measured-b",
        42,
        "Response B",
        3.8,
        24,
    )

    def add_partitioned_metrics(
        report,
        measured_mean,
        measured_response_hash,
        completion_tokens,
        warmup_mean,
    ):
        analytics = report["analytics"]
        analytics["warmup_count"] = 1
        analytics["warmup_latency"] = {
            "sample_count": 1,
            "mean_seconds": warmup_mean,
            "median_seconds": warmup_mean,
            "min_seconds": warmup_mean,
            "max_seconds": warmup_mean,
            "p95_seconds": warmup_mean,
            "population_stddev_seconds": 0.0,
        }
        analytics["measured_latency"] = {
            "sample_count": 3,
            "mean_seconds": measured_mean,
            "median_seconds": measured_mean,
            "min_seconds": measured_mean,
            "max_seconds": measured_mean,
            "p95_seconds": measured_mean,
            "population_stddev_seconds": 0.1,
        }
        analytics["warmup_token_usage"] = {
            "attempt_count": 1,
            "attempts_with_usage": 1,
            "attempts_without_usage": 0,
            "total_prompt_tokens": 23,
            "total_completion_tokens": completion_tokens,
            "total_tokens": 23 + completion_tokens,
            "mean_prompt_tokens_per_measured_attempt": 23.0,
            "mean_completion_tokens_per_measured_attempt": float(
                completion_tokens
            ),
            "mean_total_tokens_per_measured_attempt": float(
                23 + completion_tokens
            ),
        }
        analytics["measured_token_usage"] = {
            "attempt_count": 3,
            "attempts_with_usage": 3,
            "attempts_without_usage": 0,
            "total_prompt_tokens": 69,
            "total_completion_tokens": completion_tokens * 3,
            "total_tokens": (23 + completion_tokens) * 3,
            "mean_prompt_tokens_per_measured_attempt": 23.0,
            "mean_completion_tokens_per_measured_attempt": float(
                completion_tokens
            ),
            "mean_total_tokens_per_measured_attempt": float(
                23 + completion_tokens
            ),
        }
        analytics["warmup_response"] = {
            "request_id": "request-control",
            "observed_response_count": 1,
            "missing_response_count": 0,
            "distinct_response_count": 1,
            "duplicate_observation_rate": 0.0,
            "dominant_response_share": 1.0,
            "first_response_match_rate": 1.0,
            "variants": [{"sha256": f"warmup-{measured_response_hash}", "occurrences": 1}],
        }
        analytics["measured_response"] = {
            "request_id": "request-control",
            "observed_response_count": 3,
            "missing_response_count": 0,
            "distinct_response_count": 1,
            "duplicate_observation_rate": 2 / 3,
            "dominant_response_share": 1.0,
            "first_response_match_rate": 1.0,
            "variants": [{"sha256": measured_response_hash, "occurrences": 3}],
        }

    add_partitioned_metrics(report_a, 1.5, "shared-measured-hash", 20, 4.0)
    add_partitioned_metrics(report_b, 2.0, "shared-measured-hash", 24, 5.0)

    report_a["analytics"]["configuration"]["runtime_metadata"] = {
        "runtime_name": "LM Studio",
        "context_length": 4096,
        "model_artifact_sha256": "same-model-hash",
    }
    report_b["analytics"]["configuration"]["model"] = (
        "qwen3:4b-instruct-2507-q4_K_M"
    )
    report_b["analytics"]["configuration"]["runtime_metadata"] = {
        "runtime_name": "Ollama",
        "context_length": 4096,
        "model_artifact_sha256": "same-model-hash",
    }

    comparison = compare_analysis_reports(report_a, report_b)

    assert comparison["measured_metric_comparison"]["mean_latency_seconds"][
        "left"
    ] == pytest.approx(1.5)
    assert comparison["measured_metric_comparison"]["mean_latency_seconds"][
        "right"
    ] == pytest.approx(2.0)
    assert comparison["warmup_metric_comparison"]["mean_latency_seconds"][
        "left"
    ] == pytest.approx(4.0)
    assert comparison["warmup_metric_comparison"]["mean_latency_seconds"][
        "right"
    ] == pytest.approx(5.0)
    assert comparison["response_comparison"][
        "exact_response_sets_identical"
    ] is False
    assert comparison["measured_response_comparison"][
        "exact_response_sets_identical"
    ] is True
    assert comparison["comparability"]["same_warmup_policy"] is True

    comparability = comparison["comparability"]
    assert comparability["same_adapter"] is True
    assert comparability["same_endpoint"] is True
    assert comparability["same_model"] is False
    assert comparability["same_model_artifact"] is True
    assert comparability["same_runtime_metadata"] is False
