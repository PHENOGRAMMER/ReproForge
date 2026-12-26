import json
from pathlib import Path

from reproforge.cli import main

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_replay_command_writes_report(tmp_path, capsys) -> None:
    output_path = tmp_path / "replay.json"

    exit_code = main(
        [
            "replay",
            str(FIXTURE_PATH),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 1
    assert stdout_report == saved_report
    assert saved_report["workload_id"] == "synthetic-buffer-failure-001"
    assert saved_report["outcome"] == "FAIL"
    assert len(saved_report["attempts"]) == 1


def test_replay_command_without_output_preserves_stdout(capsys) -> None:
    exit_code = main(["replay", str(FIXTURE_PATH)])

    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert exit_code == 1
    assert report["outcome"] == "FAIL"


def test_replay_command_reports_output_write_error(
    tmp_path,
    capsys,
) -> None:
    output_path = tmp_path / "existing-file"
    output_path.write_text("not a directory", encoding="utf-8")

    exit_code = main(
        [
            "replay",
            str(FIXTURE_PATH),
            "--output",
            str(output_path / "replay.json"),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Could not write replay report" in captured.err
