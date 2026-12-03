import json
from pathlib import Path
from zipfile import ZipFile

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
