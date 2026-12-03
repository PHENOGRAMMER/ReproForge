"""Unit tests for workload model validation."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from reproforge.core.models import WorkloadSpec

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def load_payload() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_valid_workload_is_accepted() -> None:
    workload = WorkloadSpec.model_validate(load_payload())

    assert workload.schema_version == "1.0"
    assert workload.workload_id == "synthetic-buffer-failure-001"
    assert len(workload.requests) == 3
    assert workload.requests[0].id == "request-arm"


def test_duplicate_request_ids_are_rejected() -> None:
    payload = load_payload()
    payload["requests"][1]["id"] = payload["requests"][0]["id"]

    with pytest.raises(ValidationError, match="request IDs must be unique"):
        WorkloadSpec.model_validate(payload)


def test_empty_request_list_is_rejected() -> None:
    payload = load_payload()
    payload["requests"] = []

    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(payload)


def test_non_positive_timeout_is_rejected() -> None:
    payload = load_payload()
    payload["execution"]["timeout_seconds"] = 0

    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(payload)


def test_repeat_count_must_be_positive() -> None:
    payload = load_payload()
    payload["execution"]["repeat_count"] = 0

    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(payload)


def test_unsupported_schema_version_is_rejected() -> None:
    payload = load_payload()
    payload["schema_version"] = "2.0"

    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(payload)


def test_unknown_fields_are_rejected() -> None:
    payload = load_payload()
    payload["unexpected_field"] = "not allowed"

    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(payload)


def test_request_order_must_be_preserved() -> None:
    payload = load_payload()
    payload["minimization"]["preserve_order"] = False

    with pytest.raises(ValidationError, match="preserve_order=true"):
        WorkloadSpec.model_validate(payload)


def test_empty_oracle_exception_type_is_rejected() -> None:
    payload = load_payload()
    payload["failure_oracle"]["exception_type"] = ""

    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(payload)