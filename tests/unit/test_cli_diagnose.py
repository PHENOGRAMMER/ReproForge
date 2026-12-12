import json
from pathlib import Path

from reproforge.cli import main

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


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
