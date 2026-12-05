import json
from pathlib import Path
from zipfile import ZipFile

from reproforge.artifacts.capsule import verify_capsule
from reproforge.cli import main

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_minimize_command_exports_workload_and_capsule(tmp_path, capsys):
    output_path = tmp_path / "minimized-workload.json"
    capsule_path = tmp_path / "failure-capsule.zip"

    exit_code = main(
        [
            "minimize",
            str(FIXTURE_PATH),
            "--output",
            str(output_path),
            "--capsule",
            str(capsule_path),
        ]
    )

    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert exit_code == 0
    assert report["status"] == "completed"
    assert report["original_request_count"] == 3
    assert report["minimized_request_count"] == 2
    assert report["final_outcome"] == "FAIL"
    assert report["is_1_minimal"] is True

    assert report["final_verification"]["outcome"] == "FAIL"

    assert output_path.exists()
    assert capsule_path.exists()

    exported_workload = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert [request["id"] for request in exported_workload["requests"]] == [
        "request-arm",
        "request-trigger",
    ]

    with ZipFile(capsule_path) as archive:
        assert archive.testzip() is None
        assert "manifest.json" in archive.namelist()
        assert "final_replay_report.json" in archive.namelist()


def test_minimize_command_supports_adaptive_verification(tmp_path, capsys):
    output_path = tmp_path / "adaptive-minimized-workload.json"
    capsule_path = tmp_path / "adaptive-failure-capsule.zip"

    exit_code = main(
        [
            "minimize",
            str(FIXTURE_PATH),
            "--adaptive",
            "--target-failure-rate",
            "0.05",
            "--minimum-attempts",
            "3",
            "--maximum-attempts",
            "50",
            "--output",
            str(output_path),
            "--capsule",
            str(capsule_path),
        ]
    )

    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert exit_code == 0
    assert report["status"] == "completed"
    assert report["final_verification"]["decision"] == "accepted"
    assert report["final_verification_replay_report"]["outcome"] == "FAIL"
    assert output_path.exists()
    assert capsule_path.exists()


def test_adaptive_minimize_exports_independently_verified_capsule(
    tmp_path,
    capsys,
):
    workload_path = tmp_path / "adaptive-workload.json"
    output_path = tmp_path / "adaptive-minimized.json"
    capsule_path = tmp_path / "adaptive-capsule.zip"

    payload = json.loads(
        FIXTURE_PATH.read_text(encoding="utf-8")
    )

    payload["target"]["config"][
        "intermittent_failure_schedule"
    ] = [True] * 100

    payload["execution"]["repeat_count"] = 100

    workload_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "minimize",
            str(workload_path),
            "--adaptive",
            "--target-failure-rate",
            "0.1",
            "--confidence-level",
            "0.95",
            "--minimum-attempts",
            "5",
            "--maximum-attempts",
            "100",
            "--minimum-failure-count",
            "1",
            "--output",
            str(output_path),
            "--capsule",
            str(capsule_path),
        ]
    )

    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert exit_code == 0
    assert report["status"] == "completed"

    assert report["final_adaptive_report"]["decision"] == "accepted"

    verification = report["final_verification"]

    assert verification["decision"] == "accepted"
    assert verification["candidate_index"] == (
        report["next_candidate_index"]
    )

    assert verification["failure_count"] >= 1
    assert (
        verification["confidence_sequence"]["lower_bound"]
        >= verification["policy"]["target_failure_rate"]
    )

    assert (
        report["final_verification_replay_report"]["outcome"]
        == "FAIL"
    )

    assert output_path.exists()
    assert capsule_path.exists()

    minimized = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    minimized_ids = [
        request["id"] for request in minimized["requests"]
    ]

    assert minimized_ids == report["minimized_request_ids"]

    capsule_report = verify_capsule(capsule_path)

    assert capsule_report.valid is True
    assert capsule_report.workload_id == payload["workload_id"]
    assert len(capsule_report.verified_files) == 5
    assert capsule_report.errors == []
