
"""Tests for evidence-based failure diagnosis."""

from pathlib import Path

import pytest

from reproforge.core.diagnostics import diagnose_failure
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def make_response_workload(
    oracle: dict,
    content: str,
    finish_reason: str | None = None,
) -> WorkloadSpec:
    """Build a single-request synthetic response workload."""

    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")

    request = payload["requests"][2]
    payload["requests"] = [request]

    request_id = request["id"]

    payload["target"]["config"]["response_overrides"] = {
        request_id: content,
    }

    if finish_reason is not None:
        payload["target"]["config"]["finish_reason_overrides"] = {
            request_id: finish_reason,
        }

    payload["failure_oracle"] = {
        **oracle,
        "request_id": request_id,
    }

    return WorkloadSpec.model_validate(payload)


def test_diagnoses_declared_exception_signature():
    workload = load_workload(FIXTURE_PATH)
    replay = ReplayEngine().replay(workload)

    assert replay.outcome is ReplayOutcome.FAIL

    diagnosis = diagnose_failure(workload, replay)

    assert diagnosis.diagnosis_status == "completed"
    assert diagnosis.root_cause_status == "not_established"

    observation = next(
        item
        for item in diagnosis.observations
        if item.code == "declared_exception_observed"
    )

    assert observation.category == "exception"
    assert observation.severity == "error"
    assert observation.attempt_number == 1

    evidence_paths = [
        item.path for item in observation.evidence
    ]

    assert "attempts[0].exception_type" in evidence_paths
    assert "attempts[0].exception_message" in evidence_paths


def test_diagnoses_known_bad_response_signature():
    workload = make_response_workload(
        {
            "kind": "response_signature",
            "match": "equals",
            "value": "synthetic response: control",
        },
        content="synthetic response: control",
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.FAIL
    assert diagnosis.diagnosis_status == "completed"

    observation = next(
        item
        for item in diagnosis.observations
        if item.code == "known_bad_response_observed"
    )

    assert observation.category == "response"
    assert observation.details["match_type"] == "equals"
    assert observation.details["response_length_characters"] > 0

    assert any(
        item.path == "attempts[0].outputs[0].content"
        for item in observation.evidence
    )


def test_diagnoses_response_expectation_violation():
    workload = make_response_workload(
        {
            "kind": "response_expectation",
            "match": "equals",
            "value": "EXPECTED_RESPONSE",
        },
        content="incorrect response",
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.FAIL
    assert diagnosis.diagnosis_status == "completed"

    assert any(
        item.code == "response_expectation_violated"
        for item in diagnosis.observations
    )

    assert any(
        item.code == "response_contract_mismatch"
        for item in diagnosis.hypotheses
    )


def test_diagnoses_invalid_json_response():
    workload = make_response_workload(
        {
            "kind": "json_schema_expectation",
            "json_schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "integer"},
                },
                "required": ["answer"],
            },
        },
        content='{"answer":',
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.FAIL
    assert diagnosis.diagnosis_status == "completed"

    observation = next(
        item
        for item in diagnosis.observations
        if item.code == "invalid_json_response"
    )

    assert observation.category == "schema"
    assert observation.details["line"] == 1
    assert observation.details["response_sha256"]

    assert any(
        item.code == "json_format_adherence"
        for item in diagnosis.hypotheses
    )


def test_diagnoses_json_schema_violation():
    workload = make_response_workload(
        {
            "kind": "json_schema_expectation",
            "json_schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "integer"},
                },
                "required": ["answer"],
                "additionalProperties": False,
            },
        },
        content='{"answer":"forty-two"}',
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.FAIL
    assert diagnosis.diagnosis_status == "completed"

    observation = next(
        item
        for item in diagnosis.observations
        if item.code == "json_schema_violation"
    )

    assert observation.details["instance_path"] == "$['answer']"
    assert observation.details["response_sha256"]

    assert any(
        item.code == "structured_output_contract_mismatch"
        for item in diagnosis.hypotheses
    )


def test_diagnoses_generation_truncation():
    workload = make_response_workload(
        {
            "kind": "completion_integrity",
        },
        content='{"status":"partial"}',
        finish_reason="length",
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.FAIL
    assert diagnosis.diagnosis_status == "completed"

    observation = next(
        item
        for item in diagnosis.observations
        if item.code == "completion_truncated"
    )

    assert observation.details["observed_finish_reason"] == "length"

    assert any(
        item.code == "generation_limit_reached"
        for item in diagnosis.hypotheses
    )


def test_diagnoses_missing_required_completion_marker():
    workload = make_response_workload(
        {
            "kind": "completion_integrity",
            "required_markers": ["<ANSWER_COMPLETE>"],
        },
        content='{"status":"complete"}',
        finish_reason="stop",
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.FAIL
    assert diagnosis.diagnosis_status == "completed"

    observation = next(
        item
        for item in diagnosis.observations
        if item.code == "required_completion_marker_missing"
    )

    assert observation.details["missing_markers"] == [
        "<ANSWER_COMPLETE>"
    ]

    assert any(
        item.code == "semantic_completion_contract_mismatch"
        for item in diagnosis.hypotheses
    )


def test_no_failure_returns_no_failure_diagnosis():
    workload = make_response_workload(
        {
            "kind": "response_signature",
            "match": "contains",
            "value": "known bad response",
        },
        content="normal synthetic response",
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.PASS
    assert diagnosis.diagnosis_status == "no_failure"
    assert diagnosis.observations[0].code == "no_failure_observed"
    assert diagnosis.hypotheses == []


def test_inconclusive_replay_reports_insufficient_evidence():
    workload = make_response_workload(
        {
            "kind": "completion_integrity",
        },
        content="Response without termination metadata.",
    )

    replay = ReplayEngine().replay(workload)
    diagnosis = diagnose_failure(workload, replay)

    assert replay.outcome is ReplayOutcome.INCONCLUSIVE
    assert diagnosis.diagnosis_status == "insufficient_evidence"

    assert diagnosis.observations[0].code == "replay_inconclusive"
    assert diagnosis.hypotheses == []


def test_rejects_workload_and_replay_id_mismatch():
    workload = load_workload(FIXTURE_PATH)
    replay = ReplayEngine().replay(workload)

    replay.workload_id = "different-workload"

    with pytest.raises(
        ValueError,
        match="workload ID does not match",
    ):
        diagnose_failure(workload, replay)


def test_rejects_inconsistent_replay_aggregate_outcome():
    workload = load_workload(FIXTURE_PATH)
    replay = ReplayEngine().replay(workload)

    replay.outcome = ReplayOutcome.PASS

    with pytest.raises(
        ValueError,
        match="inconsistent with its attempts",
    ):
        diagnose_failure(workload, replay)
