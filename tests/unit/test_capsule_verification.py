import hashlib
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

def write_modified_capsule(
    entries: dict[str, bytes],
    output_path: Path,
    refresh_manifest_for: set[str] | None = None,
) -> Path:
    """Write modified capsule entries and refresh selected checksums."""

    manifest = json.loads(entries["manifest.json"])

    for name in refresh_manifest_for or set():
        content = entries[name]
        manifest["files"][name] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }

    entries["manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    with ZipFile(
        output_path,
        "w",
        compression=ZIP_DEFLATED,
    ) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    return output_path

def test_valid_capsule_passes_verification(tmp_path):
    capsule_path = build_capsule(tmp_path / "valid-capsule.zip")

    report = verify_capsule(capsule_path)

    assert report.valid is True
    assert report.workload_id == "synthetic-buffer-failure-001"
    assert len(report.verified_files) == 8
    assert report.errors == []


def test_legacy_schema_1_0_capsule_remains_valid(tmp_path):
    current_path = build_capsule(tmp_path / "current.zip")
    legacy_path = tmp_path / "legacy.zip"

    with ZipFile(current_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    manifest = json.loads(entries["manifest.json"])
    manifest["schema_version"] = "1.0"
    legacy_only_files = {
        "original_replay_report.json",
        "original_diagnosis.json",
        "minimized_diagnosis.json",
    }

    for name in legacy_only_files:
        entries.pop(name)
        manifest["files"].pop(name)

    minimization = json.loads(entries["minimization_report.json"])
    minimization.pop("original_replay_report", None)

    entries["minimization_report.json"] = (
        json.dumps(minimization, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    minimization_bytes = entries["minimization_report.json"]

    manifest["files"]["minimization_report.json"] = {
        "sha256": hashlib.sha256(minimization_bytes).hexdigest(),
        "size_bytes": len(minimization_bytes),
    }

    entries["manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    with ZipFile(legacy_path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    report = verify_capsule(legacy_path)

    assert report.valid is True
    assert report.workload_id == "synthetic-buffer-failure-001"
    assert len(report.verified_files) == 5
    assert report.errors == []


def test_capsule_rejects_incorrect_diagnosis_replay_hash(tmp_path):
    original_path = build_capsule(tmp_path / "original.zip")
    tampered_path = tmp_path / "tampered-diagnosis.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    diagnosis = json.loads(entries["minimized_diagnosis.json"])
    diagnosis["replay_report_sha256"] = "0" * 64

    entries["minimized_diagnosis.json"] = (
        json.dumps(diagnosis, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    manifest = json.loads(entries["manifest.json"])
    diagnosis_bytes = entries["minimized_diagnosis.json"]

    manifest["files"]["minimized_diagnosis.json"] = {
        "sha256": hashlib.sha256(diagnosis_bytes).hexdigest(),
        "size_bytes": len(diagnosis_bytes),
    }

    entries["manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    with ZipFile(tampered_path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    report = verify_capsule(tampered_path)

    assert report.valid is False
    assert any(
        "Diagnosis replay hash" in error
        for error in report.errors
    )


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


def test_capsule_rejects_modified_diagnosis_with_valid_checksum(tmp_path):
    original_path = build_capsule(tmp_path / "original.zip")
    modified_path = tmp_path / "modified-diagnosis.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    diagnosis = json.loads(entries["minimized_diagnosis.json"])
    diagnosis["diagnosis"]["summary"] += " Tampered evidence."

    entries["minimized_diagnosis.json"] = (
        json.dumps(diagnosis, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    write_modified_capsule(
        entries,
        modified_path,
        refresh_manifest_for={"minimized_diagnosis.json"},
    )

    report = verify_capsule(modified_path)

    assert report.valid is False
    assert any(
        "Archived diagnosis does not match" in error
        for error in report.errors
    )


def test_capsule_rejects_diagnosis_workload_id_mismatch(tmp_path):
    original_path = build_capsule(tmp_path / "original.zip")
    modified_path = tmp_path / "wrong-diagnosis-workload.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    diagnosis = json.loads(entries["minimized_diagnosis.json"])
    diagnosis["diagnosis"]["workload_id"] = "different-workload"

    entries["minimized_diagnosis.json"] = (
        json.dumps(diagnosis, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    write_modified_capsule(
        entries,
        modified_path,
        refresh_manifest_for={"minimized_diagnosis.json"},
    )

    report = verify_capsule(modified_path)

    assert report.valid is False
    assert any(
        "Diagnosis belongs to a different workload" in error
        for error in report.errors
    )


def test_capsule_rejects_original_replay_inconsistent_with_minimization(
    tmp_path,
):
    original_path = build_capsule(tmp_path / "original.zip")
    modified_path = tmp_path / "inconsistent-original-replay.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    minimization = json.loads(entries["minimization_report.json"])

    minimization["original_replay_report"]["outcome"] = "PASS"

    entries["minimization_report.json"] = (
        json.dumps(minimization, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    write_modified_capsule(
        entries,
        modified_path,
        refresh_manifest_for={"minimization_report.json"},
    )

    report = verify_capsule(modified_path)

    assert report.valid is False
    assert any(
        "Original replay does not match the minimization report"
        in error
        for error in report.errors
    )


def test_capsule_rejects_original_outcome_inconsistent_with_original_replay(
    tmp_path,
):
    original_path = build_capsule(tmp_path / "original.zip")
    modified_path = tmp_path / "inconsistent-original-outcome.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    minimization = json.loads(entries["minimization_report.json"])
    minimization["original_outcome"] = "PASS"

    entries["minimization_report.json"] = (
        json.dumps(minimization, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    write_modified_capsule(
        entries,
        modified_path,
        refresh_manifest_for={"minimization_report.json"},
    )

    report = verify_capsule(modified_path)

    assert report.valid is False
    assert any(
        "Original outcome does not match the original replay report"
        in error
        for error in report.errors
    )


def test_capsule_rejects_unsupported_schema_version(tmp_path):
    original_path = build_capsule(tmp_path / "original.zip")
    modified_path = tmp_path / "unsupported-schema.zip"

    with ZipFile(original_path, "r") as source:
        entries = {
            name: source.read(name)
            for name in source.namelist()
        }

    manifest = json.loads(entries["manifest.json"])
    manifest["schema_version"] = "9.9"

    entries["manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    write_modified_capsule(entries, modified_path)

    report = verify_capsule(modified_path)

    assert report.valid is False
    assert any(
        "Unsupported capsule schema version" in error
        for error in report.errors
    )
