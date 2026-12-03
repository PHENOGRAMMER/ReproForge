import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from reproforge.artifacts.capsule import (
    create_capsule,
    verify_capsule,
)
from reproforge.cli import main
from reproforge.core.loader import load_workload
from reproforge.core.replay import ReplayEngine
from reproforge.minimizers import RequestMinimizer

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def build_capsule(output_path):
    workload = load_workload(FIXTURE_PATH)
    minimization = RequestMinimizer().minimize(workload)
    replay = ReplayEngine().replay(minimization.minimized_workload)

    return create_capsule(
        output_path,
        workload,
        minimization,
        replay,
    )


def test_valid_capsule_passes_verification(tmp_path):
    capsule_path = build_capsule(tmp_path / "valid-capsule.zip")

    report = verify_capsule(capsule_path)

    assert report.valid is True
    assert report.workload_id == "synthetic-buffer-failure-001"
    assert len(report.verified_files) == 5
    assert report.errors == []


def test_tampered_capsule_fails_checksum_verification(tmp_path):
    original_path = build_capsule(tmp_path / "original.zip")
    tampered_path = tmp_path / "tampered.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    entries["minimized_workload.json"] = entries["minimized_workload.json"][:-1] + b" "

    with ZipFile(tampered_path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    report = verify_capsule(tampered_path)

    assert report.valid is False
    assert any("SHA-256 mismatch" in error for error in report.errors)


def test_capsule_with_unexpected_entry_is_rejected(tmp_path):
    original_path = build_capsule(tmp_path / "original.zip")
    modified_path = tmp_path / "extra-entry.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    entries["unexpected.txt"] = b"untrusted extra content"

    with ZipFile(modified_path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    report = verify_capsule(modified_path)

    assert report.valid is False
    assert any("Unexpected capsule contents" in error for error in report.errors)


def test_verify_capsule_cli_command(tmp_path, capsys):
    capsule_path = build_capsule(tmp_path / "cli-capsule.zip")

    exit_code = main(
        [
            "verify-capsule",
            str(capsule_path),
        ]
    )

    captured = capsys.readouterr()
    result = json.loads(captured.out)

    assert exit_code == 0
    assert result["valid"] is True
    assert result["workload_id"] == "synthetic-buffer-failure-001"
