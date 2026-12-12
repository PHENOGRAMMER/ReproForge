import pytest

from reproforge.core.models import CompletionIntegrityOracle
from reproforge.core.oracle import ReplayOutcome, evaluate_response_oracle


def make_oracle(**overrides):
    payload = {
        "kind": "completion_integrity",
        "request_id": "completion-target",
    }
    payload.update(overrides)
    return CompletionIntegrityOracle.model_validate(payload)


def test_length_finish_reason_fails_even_when_json_is_valid():
    oracle = make_oracle()

    evaluation = evaluate_response_oracle(
        oracle,
        {
            "request_id": "completion-target",
            "content": '{"status":"partial"}',
            "finish_reason": "length",
        },
    )

    assert evaluation.outcome is ReplayOutcome.FAIL
    assert "truncation" in evaluation.reason


def test_accepted_finish_reason_and_all_markers_pass():
    oracle = make_oracle(
        required_markers=["<ANSWER_COMPLETE>", "<END>"],
    )

    evaluation = evaluate_response_oracle(
        oracle,
        {
            "request_id": "completion-target",
            "content": "Answer <ANSWER_COMPLETE> done <END>",
            "finish_reason": "stop",
        },
    )

    assert evaluation.outcome is ReplayOutcome.PASS


def test_missing_required_marker_fails():
    oracle = make_oracle(required_markers=["<END>"])

    evaluation = evaluate_response_oracle(
        oracle,
        {
            "request_id": "completion-target",
            "content": "Answer <ANSWER_COMPLETE>",
            "finish_reason": "stop",
        },
    )

    assert evaluation.outcome is ReplayOutcome.FAIL
    assert "<END>" in evaluation.reason


@pytest.mark.parametrize(
    "response",
    [
        {"content": "answer"},
        {"content": "answer", "finish_reason": None},
    ],
)
def test_required_missing_finish_reason_is_inconclusive(response):
    evaluation = evaluate_response_oracle(make_oracle(), response)

    assert evaluation.outcome is ReplayOutcome.INCONCLUSIVE
    assert "did not include a finish_reason" in evaluation.reason


def test_unknown_finish_reason_is_inconclusive():
    evaluation = evaluate_response_oracle(
        make_oracle(),
        {"content": "answer", "finish_reason": "tool_calls"},
    )

    assert evaluation.outcome is ReplayOutcome.INCONCLUSIVE
    assert "was not accepted" in evaluation.reason


def test_finish_reason_is_normalized_before_matching():
    evaluation = evaluate_response_oracle(
        make_oracle(),
        {"content": "answer", "finish_reason": " STOP "},
    )

    assert evaluation.outcome is ReplayOutcome.PASS


def test_optional_finish_reason_still_requires_markers():
    oracle = make_oracle(
        require_finish_reason=False,
        required_markers=["<END>"],
    )

    evaluation = evaluate_response_oracle(
        oracle,
        {"content": "answer <END>"},
    )

    assert evaluation.outcome is ReplayOutcome.PASS
