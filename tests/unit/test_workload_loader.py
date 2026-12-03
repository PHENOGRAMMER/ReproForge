"""Unit tests for JSON workload loading."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from reproforge.core.loader import WorkloadFileError, load_workload

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_load_valid_workload() -> None:
    workload = load_workload(FIXTURE_PATH)

    assert workload.target.adapter == "synthetic"
    assert workload.execution.seed == 42


def test_load_workload_with_utf8_bom(tmp_path: Path) -> None:
    source = FIXTURE_PATH.read_text(encoding="utf-8")
    path = tmp_path / "bom_workload.json"
    path.write_text(source, encoding="utf-8-sig")

    workload = load_workload(path)

    assert workload.workload_id == "synthetic-buffer-failure-001"


def test_invalid_json_raises_file_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{ invalid json", encoding="utf-8")

    with pytest.raises(WorkloadFileError, match="Invalid JSON"):
        load_workload(path)


def test_missing_file_raises_file_error(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(WorkloadFileError, match="Could not read"):
        load_workload(path)


def test_schema_errors_propagate(tmp_path: Path) -> None:
    path = tmp_path / "bad_schema.json"
    path.write_text(json.dumps({"schema_version": "wrong"}), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_workload(path)