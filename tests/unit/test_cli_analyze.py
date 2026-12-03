import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from reproforge.cli import main
from reproforge.core.analytics import analyze_experiment
from reproforge.core.loader import load_workload
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayReport

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_analyze_command_writes_combined_report(tmp_path, capsys):
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")

    payload["workload_id"] = "analytics-cli-test-001"
    payload["requests"][1]["input"]["prompt"] = "control"
    payload["failure_oracle"] = {
        "kind": "response_expectation",
        "request_id": "request-control",
        "match": "equals",
        "value": "synthetic response: control",
    }
    payload["execution"]["repeat_count"] = 2

    workload_path = tmp_path / "analytics-workload.json"
    workload_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    report_path = tmp_path / "analytics-report.json"

    exit_code = main(
        [
            "analyze",
            str(workload_path),
            "--output",
            str(report_path),
        ]
    )

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert stdout_report == saved_report

    assert saved_report["replay_report"]["outcome"] == "PASS"

    analytics = saved_report["analytics"]
    assert analytics["attempt_count"] == 2
    assert analytics["pass_count"] == 2
    assert analytics["fail_count"] == 0
    assert analytics["response"]["observed_response_count"] == 2
    assert analytics["response"]["distinct_response_count"] == 1
    assert analytics["response"]["dominant_response_share"] == 1.0


def test_reanalyze_reuses_saved_replay_without_running_inference(
    tmp_path,
    capsys,
    monkeypatch,
):
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")

    payload["workload_id"] = "offline-reanalysis-test-001"
    payload["requests"][1]["input"]["prompt"] = "control"
    payload["execution"]["repeat_count"] = 3
    payload["failure_oracle"] = {
        "kind": "response_expectation",
        "request_id": "request-control",
        "match": "equals",
        "value": "synthetic response: control",
    }

    workload_path = tmp_path / "workload.json"
    workload_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    workload = load_workload(workload_path)

    attempts = [
        ReplayAttempt(
            attempt=number,
            outcome=ReplayOutcome.PASS,
            started_at=datetime(2026, 12, 1, 10, number, tzinfo=UTC),
            duration_seconds=duration,
            outputs=[
                {
                    "request_id": "request-control",
                    "content": "synthetic response: control",
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                    },
                }
            ],
            reason="Expected response matched.",
        )
        for number, duration in enumerate(
            (10.0, 2.0, 2.2),
            start=1,
        )
    ]

    replay = ReplayReport(
        workload_id=workload.workload_id,
        outcome=ReplayOutcome.PASS,
        attempts=attempts,
    )

    # Create a report in the older format to test backward compatibility.
    old_analytics = analyze_experiment(
        workload,
        replay,
        warmup_count=0,
    ).model_dump(mode="json")

    for field in (
        "warmup_count",
        "warmup_latency",
        "measured_latency",
        "warmup_response",
        "measured_response",
        "warmup_token_usage",
        "measured_token_usage",
    ):
        old_analytics.pop(field)

    old_analytics["configuration"].pop("runtime_metadata", None)

    old_report = {
        "replay_report": replay.model_dump(mode="json"),
        "analytics": old_analytics,
    }

    old_report_path = tmp_path / "old-analysis.json"
    old_report_path.write_text(
        json.dumps(old_report, indent=2),
        encoding="utf-8",
    )

    output_path = tmp_path / "reanalyzed.json"

    def unexpected_inference(*args, **kwargs):
        pytest.fail(
            "Reanalysis must not invoke the inference engine."
        )

    monkeypatch.setattr(
        "reproforge.cli.ReplayEngine.replay",
        unexpected_inference,
    )

    exit_code = main(
        [
            "reanalyze",
            str(workload_path),
            str(old_report_path),
            "--warmup-count",
            "1",
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()

    stdout_report = json.loads(captured.out)
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert stdout_report == saved_report

    # Original replay evidence is preserved.
    assert saved_report["replay_report"] == old_report["replay_report"]

    analytics = saved_report["analytics"]

    assert analytics["attempt_count"] == 3
    assert analytics["warmup_count"] == 1

    assert analytics["warmup_latency"]["sample_count"] == 1
    assert analytics["warmup_latency"]["mean_seconds"] == pytest.approx(10.0)

    assert analytics["measured_latency"]["sample_count"] == 2
    assert analytics["measured_latency"]["mean_seconds"] == pytest.approx(2.1)