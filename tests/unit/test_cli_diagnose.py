import json
from pathlib import Path

from reproforge.cli import main
from reproforge.core.replay import ReplayEngine

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def create_replay_report(tmp_path) -> Path:
    from reproforge.core.loader import load_workload

    workload = load_workload(FIXTURE_PATH)
    replay = ReplayEngine().replay(workload)

    report_path = tmp_path / "replay.json"
    report_path.write_text(
        json.dumps(replay.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    return report_path


def test_diagnose_command_writes_report(tmp_path, capsys) -> None:
    output_path = tmp_path / "diagnosis.json"

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert stdout_report == saved_report
    assert saved_report["diagnosis_status"] == "completed"
    assert any(
        observation["code"] == "declared_exception_observed"
        for observation in saved_report["observations"]
    )


def test_offline_diagnosis_uses_saved_replay_report(
    tmp_path,
    capsys,
    monkeypatch,
) -> None:
    replay_path = create_replay_report(tmp_path)
    output_path = tmp_path / "diagnosis.json"

    def unexpected_replay(*args, **kwargs):
        raise AssertionError("Offline diagnosis must not execute ReplayEngine.")

    monkeypatch.setattr(ReplayEngine, "replay", unexpected_replay)

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--replay-report",
            str(replay_path),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert stdout_report == saved_report
    assert saved_report["diagnosis_status"] == "completed"
    assert any(
        observation["code"] == "declared_exception_observed"
        for observation in saved_report["observations"]
    )


def test_offline_diagnosis_rejects_workload_id_mismatch(
    tmp_path,
    capsys,
) -> None:
    replay_path = create_replay_report(tmp_path)
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    payload["workload_id"] = "different-workload"
    replay_path.write_text(json.dumps(payload), encoding="utf-8")

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--replay-report",
            str(replay_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "workload ID does not match" in captured.err


def test_offline_diagnosis_rejects_inconsistent_aggregate_outcome(
    tmp_path,
    capsys,
) -> None:
    replay_path = create_replay_report(tmp_path)
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    payload["outcome"] = "PASS"
    replay_path.write_text(json.dumps(payload), encoding="utf-8")

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--replay-report",
            str(replay_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "inconsistent with its attempts" in captured.err


def test_offline_diagnosis_rejects_invalid_json(
    tmp_path,
    capsys,
) -> None:
    replay_path = tmp_path / "invalid.json"
    replay_path.write_text("{invalid json", encoding="utf-8")

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--replay-report",
            str(replay_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Could not read replay report" in captured.err


def test_offline_diagnosis_rejects_invalid_report_schema(
    tmp_path,
    capsys,
) -> None:
    replay_path = tmp_path / "invalid-schema.json"
    replay_path.write_text(
        json.dumps({"workload_id": "missing-fields"}),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--replay-report",
            str(replay_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Invalid replay report" in captured.err


def test_offline_diagnosis_reports_missing_replay_file(
    tmp_path,
    capsys,
) -> None:
    replay_path = tmp_path / "missing.json"

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--replay-report",
            str(replay_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Could not read replay report" in captured.err


def test_diagnose_reports_output_write_error(
    tmp_path,
    capsys,
) -> None:
    output_path = tmp_path / "existing-file"
    output_path.write_text("not a directory", encoding="utf-8")

    exit_code = main(
        [
            "diagnose",
            str(FIXTURE_PATH),
            "--output",
            str(output_path / "diagnosis.json"),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Could not write diagnosis report" in captured.err
