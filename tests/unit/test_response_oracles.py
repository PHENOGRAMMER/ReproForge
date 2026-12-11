from pathlib import Path

import pytest
from pydantic import ValidationError

import reproforge.core.replay as replay_module
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine
from reproforge.minimizers import RequestMinimizer

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def make_response_workload(oracle):
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")
    payload["requests"] = [payload["requests"][2]]
    payload["failure_oracle"] = oracle
    return WorkloadSpec.model_validate(payload)


def test_response_signature_exact_match_reproduces_failure():
    workload = make_response_workload(
        {
            "kind": "response_signature",
            "request_id": "request-control",
            "match": "equals",
            "value": "synthetic response: control",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.FAIL
    assert "signature matched" in report.attempts[0].reason
    assert report.attempts[0].outputs[0]["content"] == (
        "synthetic response: control"
    )


def test_response_signature_substring_match_reproduces_failure():
    workload = make_response_workload(
        {
            "kind": "response_signature",
            "request_id": "request-control",
            "match": "contains",
            "value": "response: control",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.FAIL


def test_response_signature_absence_is_pass():
    workload = make_response_workload(
        {
            "kind": "response_signature",
            "request_id": "request-control",
            "match": "contains",
            "value": "known bad response",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.PASS
    assert "was not observed" in report.attempts[0].reason


def test_response_expectation_substring_match_is_pass():
    workload = make_response_workload(
        {
            "kind": "response_expectation",
            "request_id": "request-control",
            "match": "contains",
            "value": "response: control",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.PASS
    assert "condition matched" in report.attempts[0].reason


def test_response_expectation_exact_mismatch_is_failure():
    workload = make_response_workload(
        {
            "kind": "response_expectation",
            "request_id": "request-control",
            "match": "equals",
            "value": "EXPECTED_CORRECT_RESPONSE",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.FAIL
    assert "condition was violated" in report.attempts[0].reason


def test_json_schema_expectation_accepts_valid_schema():
    workload = make_response_workload(
        {
            "kind": "json_schema_expectation",
            "request_id": "request-control",
            "json_schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        }
    )

    assert workload.failure_oracle.kind == "json_schema_expectation"


def test_json_schema_expectation_rejects_invalid_schema():
    with pytest.raises(
        ValidationError,
        match="json_schema is not a valid JSON Schema",
    ):
        make_response_workload(
            {
                "kind": "json_schema_expectation",
                "request_id": "request-control",
                "json_schema": {"type": "not-a-json-schema-type"},
            }
        )


def test_missing_response_content_is_inconclusive(monkeypatch):
    class MissingContentAdapter:
        def __init__(self, config=None, attempt_number=1):
            pass

        def execute(self, request):
            return {"request_id": request.id}

        def close(self):
            pass

    monkeypatch.setattr(
        replay_module,
        "SyntheticAdapter",
        MissingContentAdapter,
    )

    workload = make_response_workload(
        {
            "kind": "response_signature",
            "request_id": "request-control",
            "match": "contains",
            "value": "bad response",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.INCONCLUSIVE
    assert "without a normalized 'content' field" in (
        report.attempts[0].reason
    )


def test_non_string_response_content_is_inconclusive(monkeypatch):
    class MalformedContentAdapter:
        def __init__(self, config=None, attempt_number=1):
            pass

        def execute(self, request):
            return {
                "request_id": request.id,
                "content": 123,
            }

        def close(self):
            pass

    monkeypatch.setattr(
        replay_module,
        "SyntheticAdapter",
        MalformedContentAdapter,
    )

    workload = make_response_workload(
        {
            "kind": "response_expectation",
            "request_id": "request-control",
            "match": "equals",
            "value": "expected",
        }
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.INCONCLUSIVE
    assert "non-string response content" in report.attempts[0].reason


def test_response_oracle_must_reference_existing_request():
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")
    payload["failure_oracle"] = {
        "kind": "response_signature",
        "request_id": "missing-request",
        "match": "contains",
        "value": "bad response",
    }

    with pytest.raises(
        ValidationError,
        match="response oracle request_id",
    ):
        WorkloadSpec.model_validate(payload)


def test_json_schema_oracle_must_reference_existing_request():
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")
    payload["failure_oracle"] = {
        "kind": "json_schema_expectation",
        "request_id": "missing-request",
        "json_schema": {"type": "object"},
    }

    with pytest.raises(
        ValidationError,
        match="response oracle request_id",
    ):
        WorkloadSpec.model_validate(payload)


def test_minimizer_preserves_response_oracle_target_request():
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")

    # Keep this workload non-failing under the exception oracle.
    # Both inference requests now produce a normal response.
    payload["requests"][1]["input"]["prompt"] = "control"

    payload["failure_oracle"] = {
        "kind": "response_signature",
        "request_id": "request-control",
        "match": "contains",
        "value": "synthetic response: control",
    }

    workload = WorkloadSpec.model_validate(payload)

    report = RequestMinimizer().minimize(workload)

    assert report.status == "completed"
    assert report.original_outcome is ReplayOutcome.FAIL
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.minimized_request_ids == ["request-control"]
    assert report.minimized_workload.failure_oracle.request_id == (
        "request-control"
    )
    assert report.is_1_minimal is True
    assert report.minimized_request_count == 1
