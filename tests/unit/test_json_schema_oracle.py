from pathlib import Path

import pytest

from reproforge.adapters.synthetic import SyntheticAdapter, SyntheticAdapterError
from reproforge.core.adaptive_replay import AdaptiveReplayPolicy
from reproforge.core.analytics import analyze_experiment
from reproforge.core.loader import load_workload
from reproforge.core.models import JsonSchemaExpectationOracle, WorkloadSpec
from reproforge.core.oracle import ReplayOutcome, evaluate_response_oracle
from reproforge.core.replay import ReplayEngine
from reproforge.minimizers import RequestMinimizer
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveRequestMinimizer,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "integer"},
    },
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    "response_overrides",
    [
        [],
        {"": "content"},
        {"json-target": 42},
    ],
)
def test_synthetic_adapter_rejects_invalid_response_overrides(
    response_overrides,
):
    with pytest.raises(
        SyntheticAdapterError,
        match="response_overrides must map non-empty request IDs",
    ):
        SyntheticAdapter({"response_overrides": response_overrides})


def make_json_schema_workload(content: str) -> WorkloadSpec:
    payload = load_workload(FIXTURE_PATH).model_dump(mode="python")
    payload["target"]["config"] = {
        "response_overrides": {
            "json-target": content,
        }
    }
    payload["requests"] = [
        {
            "id": "setup-initialize",
            "input": {"action": "initialize"},
            "parameters": {},
        },
        {
            "id": "setup-load",
            "input": {"action": "load"},
            "parameters": {},
        },
        {
            "id": "json-target",
            "input": {
                "action": "infer",
                "prompt": "Return a JSON object containing an integer answer.",
            },
            "parameters": {},
        },
    ]
    payload["failure_oracle"] = {
        "kind": "json_schema_expectation",
        "request_id": "json-target",
        "json_schema": JSON_SCHEMA,
    }
    return WorkloadSpec.model_validate(payload)


@pytest.mark.parametrize(
    ("content", "outcome"),
    [
        ('{"answer": 42}', ReplayOutcome.PASS),
        ('{"answer": "forty-two"}', ReplayOutcome.FAIL),
        ("{}", ReplayOutcome.FAIL),
        ("not json", ReplayOutcome.FAIL),
    ],
)
def test_json_schema_response_evaluation(content, outcome):
    report = ReplayEngine().replay(make_json_schema_workload(content))

    assert report.outcome is outcome
    if outcome is ReplayOutcome.FAIL:
        assert report.attempts[0].reason


@pytest.mark.parametrize("response", [{}, {"content": None}, {"content": 42}])
def test_json_schema_oracle_fails_for_missing_or_non_string_content(response):
    oracle = JsonSchemaExpectationOracle(
        kind="json_schema_expectation",
        request_id="json-target",
        json_schema=JSON_SCHEMA,
    )

    evaluation = evaluate_response_oracle(oracle, response)

    assert evaluation.outcome is ReplayOutcome.FAIL
    assert "Expected a JSON text response" in evaluation.reason


def test_json_schema_oracle_integrates_with_analytics():
    workload = make_json_schema_workload('{"answer": "incorrect"}')
    replay = ReplayEngine().replay(workload)

    report = analyze_experiment(workload, replay, warmup_count=0)

    assert report.response is not None
    assert report.response.request_id == "json-target"
    assert report.response.observed_response_count == 1
    assert report.response.missing_response_count == 0


def test_minimizer_preserves_json_schema_oracle_target_request():
    workload = make_json_schema_workload('{"answer": "incorrect"}')

    report = RequestMinimizer().minimize(workload)

    assert report.status == "completed"
    assert report.original_outcome is ReplayOutcome.FAIL
    assert report.final_outcome is ReplayOutcome.FAIL
    assert "json-target" in report.minimized_request_ids
    assert report.minimized_workload.failure_oracle.request_id == "json-target"


def test_adaptive_minimizer_preserves_json_schema_oracle_target_request():
    payload = make_json_schema_workload(
        '{"answer": "incorrect"}'
    ).model_dump(mode="python")
    payload["requests"].insert(
        2,
        {
            "id": "setup-stabilize",
            "input": {"action": "stabilize"},
            "parameters": {},
        },
    )
    workload = WorkloadSpec.model_validate(payload)

    report = AdaptiveRequestMinimizer().minimize(
        workload,
        AdaptiveReplayPolicy(
            target_failure_rate=0.05,
            confidence_level=0.8,
            minimum_attempts=2,
            maximum_attempts=2,
        ),
    )

    assert report.status == "completed"
    assert report.final_outcome is ReplayOutcome.FAIL
    assert report.minimized_request_ids == ["json-target"]
    assert report.minimized_workload.failure_oracle.request_id == "json-target"

