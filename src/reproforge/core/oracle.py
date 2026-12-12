"""Declarative failure-oracle evaluation."""

import json
from enum import StrEnum
from typing import Any

from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict

from reproforge.core.models import (
    CompletionIntegrityOracle,
    ExceptionSignatureOracle,
    JsonSchemaExpectationOracle,
    ResponseExpectationOracle,
    ResponseSignatureOracle,
)


class ReplayOutcome(StrEnum):
    """Possible classifications for a replay."""

    FAIL = "FAIL"
    PASS = "PASS"
    INCONCLUSIVE = "INCONCLUSIVE"


class OracleEvaluation(BaseModel):
    """Structured result of evaluating a replay against its oracle."""

    model_config = ConfigDict(extra="forbid")

    outcome: ReplayOutcome
    reason: str


def evaluate_exception_oracle(
    oracle: ExceptionSignatureOracle,
    exception: Exception | None,
) -> OracleEvaluation:
    """Evaluate whether an observed exception matches the declared target."""

    if exception is None:
        return OracleEvaluation(
            outcome=ReplayOutcome.PASS,
            reason="No exception was raised; the target failure was not observed.",
        )

    observed_type = type(exception).__name__
    observed_message = str(exception)

    if observed_type != oracle.exception_type:
        return OracleEvaluation(
            outcome=ReplayOutcome.INCONCLUSIVE,
            reason=(
                f"Observed exception type {observed_type!r} does not match "
                f"expected type {oracle.exception_type!r}."
            ),
        )

    if (
        oracle.message_contains is not None
        and oracle.message_contains not in observed_message
    ):
        return OracleEvaluation(
            outcome=ReplayOutcome.INCONCLUSIVE,
            reason=(
                "Exception type matched, but its message did not contain "
                f"{oracle.message_contains!r}."
            ),
        )

    return OracleEvaluation(
        outcome=ReplayOutcome.FAIL,
        reason="The declared target exception signature was observed.",
    )


def evaluate_completion_integrity_oracle(
    oracle: CompletionIntegrityOracle,
    response: dict[str, Any],
) -> OracleEvaluation:
    """Evaluate generation termination and required completion markers."""
    finish_reason = response.get("finish_reason")
    if finish_reason is None:
        if oracle.require_finish_reason:
            return OracleEvaluation(
                outcome=ReplayOutcome.INCONCLUSIVE,
                reason=(
                    "Completion integrity could not be established because "
                    "the response did not include a finish_reason."
                ),
            )
    elif not isinstance(finish_reason, str) or not finish_reason.strip():
        return OracleEvaluation(
            outcome=ReplayOutcome.INCONCLUSIVE,
            reason=(
                "Completion integrity could not be established because "
                "finish_reason was not a non-empty string."
            ),
        )
    else:
        normalized_reason = finish_reason.strip().casefold()
        truncation_reasons = {
            reason.strip().casefold()
            for reason in oracle.truncation_finish_reasons
        }
        accepted_reasons = {
            reason.strip().casefold()
            for reason in oracle.accepted_finish_reasons
        }

        if normalized_reason in truncation_reasons:
            return OracleEvaluation(
                outcome=ReplayOutcome.FAIL,
                reason=(
                    "Completion integrity failed because the response "
                    f"ended with truncation finish_reason {finish_reason!r}."
                ),
            )

        if normalized_reason not in accepted_reasons:
            return OracleEvaluation(
                outcome=ReplayOutcome.INCONCLUSIVE,
                reason=(
                    "Completion integrity could not be established because "
                    f"finish_reason {finish_reason!r} was not accepted."
                ),
            )

    if oracle.required_markers:
        content = response.get("content")
        if not isinstance(content, str):
            return OracleEvaluation(
                outcome=ReplayOutcome.INCONCLUSIVE,
                reason=(
                    "Completion integrity could not be established because "
                    "response content was missing or not a string, so "
                    "required completion markers could not be checked."
                ),
            )

        missing_markers = [
            marker
            for marker in oracle.required_markers
            if marker not in content
        ]
        if missing_markers:
            return OracleEvaluation(
                outcome=ReplayOutcome.FAIL,
                reason=(
                    "Completion integrity failed because the response was "
                    "missing required completion marker(s): "
                    f"{', '.join(repr(marker) for marker in missing_markers)}."
                ),
            )

    return OracleEvaluation(
        outcome=ReplayOutcome.PASS,
        reason="Completion integrity requirements were satisfied.",
    )


def evaluate_response_oracle(
    oracle: (
        ResponseSignatureOracle
        | ResponseExpectationOracle
        | JsonSchemaExpectationOracle
        | CompletionIntegrityOracle
    ),
    response: dict[str, Any],
) -> OracleEvaluation:
    """Evaluate normalized response content against a declared oracle."""
    if isinstance(oracle, CompletionIntegrityOracle):
        return evaluate_completion_integrity_oracle(oracle, response)

    if isinstance(oracle, JsonSchemaExpectationOracle):
        content = response.get("content")
        if not isinstance(content, str):
            return OracleEvaluation(
                outcome=ReplayOutcome.FAIL,
                reason=(
                    "Expected a JSON text response, but normalized "
                    "response content was missing or not a string."
                ),
            )

        try:
            instance = json.loads(content)
        except json.JSONDecodeError as exc:
            return OracleEvaluation(
                outcome=ReplayOutcome.FAIL,
                reason=(
                    "Response content is not valid JSON "
                    f"(line {exc.lineno}, column {exc.colno}): {exc.msg}."
                ),
            )

        validator_type = validator_for(oracle.json_schema)
        validator = validator_type(oracle.json_schema)

        try:
            validator.validate(instance)
        except JsonSchemaValidationError as exc:
            return OracleEvaluation(
                outcome=ReplayOutcome.FAIL,
                reason=(
                    "Response JSON does not match the declared "
                    f"JSON Schema: {exc.message}."
                ),
            )

        return OracleEvaluation(
            outcome=ReplayOutcome.PASS,
            reason="Response JSON matches the declared JSON Schema.",
        )

    if "content" not in response:
        return OracleEvaluation(
            outcome=ReplayOutcome.INCONCLUSIVE,
            reason=(
                f"Request {oracle.request_id!r} completed without a "
                "normalized 'content' field."
            ),
        )

    content = response["content"]

    if not isinstance(content, str):
        return OracleEvaluation(
            outcome=ReplayOutcome.INCONCLUSIVE,
            reason=(
                f"Request {oracle.request_id!r} returned non-string "
                "response content."
            ),
        )

    if oracle.match == "equals":
        matched = content == oracle.value
    else:
        matched = oracle.value in content

    if isinstance(oracle, ResponseSignatureOracle):
        if matched:
            return OracleEvaluation(
                outcome=ReplayOutcome.FAIL,
                reason=(
                    f"Known bad response signature matched for request "
                    f"{oracle.request_id!r}."
                ),
            )

        return OracleEvaluation(
            outcome=ReplayOutcome.PASS,
            reason=(
                f"Known bad response signature was not observed for "
                f"request {oracle.request_id!r}."
            ),
        )

    if matched:
        return OracleEvaluation(
            outcome=ReplayOutcome.PASS,
            reason=(
                f"Expected response condition matched for request "
                f"{oracle.request_id!r}."
            ),
        )

    return OracleEvaluation(
        outcome=ReplayOutcome.FAIL,
        reason=(
            f"Expected response condition was violated for request "
            f"{oracle.request_id!r}."
        ),
    )
