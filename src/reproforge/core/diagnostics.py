
"""Evidence-based failure diagnosis for ReproForge."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Literal

from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field

from reproforge.core.models import (
    CompletionIntegrityOracle,
    ExceptionSignatureOracle,
    JsonSchemaExpectationOracle,
    ResponseExpectationOracle,
    ResponseSignatureOracle,
    WorkloadSpec,
)
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayReport


class EvidenceReference(BaseModel):
    """A precise reference to evidence in a workload or replay report."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    description: str = Field(min_length=1)


class DiagnosticObservation(BaseModel):
    """A fact directly established by the available evidence."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    attempt_number: int | None = Field(default=None, ge=1)

    category: Literal[
        "exception",
        "response",
        "schema",
        "completion",
        "replay",
    ]

    severity: Literal["info", "warning", "error"]
    message: str

    evidence: list[EvidenceReference] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class DiagnosticHypothesis(BaseModel):
    """A possible explanation supported by observations, not a proven cause."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    statement: str = Field(min_length=1)

    observed_attempts: list[int] = Field(default_factory=list)
    supporting_observation_codes: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    """Structured diagnostic result for a reproduced workload failure."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"

    workload_id: str

    diagnosis_status: Literal[
        "completed",
        "insufficient_evidence",
        "no_failure",
    ]

    root_cause_status: Literal["not_established"] = "not_established"

    summary: str

    observations: list[DiagnosticObservation] = Field(
        default_factory=list
    )

    hypotheses: list[DiagnosticHypothesis] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(default_factory=list)


def _evidence(
    path: str,
    description: str,
) -> EvidenceReference:
    """Construct a reference to one piece of diagnostic evidence."""

    return EvidenceReference(
        path=path,
        description=description,
    )


def _response_output(
    attempt: ReplayAttempt,
    request_id: str,
) -> tuple[dict[str, Any] | None, int | None]:
    """Find the normalized response belonging to the oracle target."""

    for index, output in enumerate(attempt.outputs):
        if output.get("request_id") == request_id:
            return output, index

    return None, None


def _response_fingerprint(content: str) -> str:
    """Return a stable fingerprint without copying the response text."""

    return sha256(content.encode("utf-8")).hexdigest()


def _format_json_path(parts: Any) -> str:
    """Format a JSON Schema validation path."""

    path = "$"

    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f"[{part!r}]"

    return path


def _add_observation(
    observations: list[DiagnosticObservation],
    *,
    code: str,
    attempt_number: int,
    category: Literal[
        "exception",
        "response",
        "schema",
        "completion",
        "replay",
    ],
    severity: Literal["info", "warning", "error"],
    message: str,
    evidence: list[EvidenceReference],
    details: dict[str, Any] | None = None,
) -> None:
    """Append one structured diagnostic observation."""

    observations.append(
        DiagnosticObservation(
            code=code,
            attempt_number=attempt_number,
            category=category,
            severity=severity,
            message=message,
            evidence=evidence,
            details=details or {},
        )
    )


def _add_hypothesis(
    hypotheses: list[DiagnosticHypothesis],
    *,
    code: str,
    statement: str,
    attempt_number: int,
    observation_code: str,
    limitations: list[str],
) -> None:
    """Add a hypothesis, combining evidence from repeated attempts."""

    existing = next(
        (item for item in hypotheses if item.code == code),
        None,
    )

    if existing is None:
        hypotheses.append(
            DiagnosticHypothesis(
                code=code,
                statement=statement,
                observed_attempts=[attempt_number],
                supporting_observation_codes=[observation_code],
                limitations=limitations,
            )
        )
        return

    if attempt_number not in existing.observed_attempts:
        existing.observed_attempts.append(attempt_number)

    if observation_code not in existing.supporting_observation_codes:
        existing.supporting_observation_codes.append(observation_code)


def _diagnose_exception(
    workload: WorkloadSpec,
    attempt: ReplayAttempt,
    attempt_index: int,
    observations: list[DiagnosticObservation],
) -> None:
    """Analyze an exception-signature failure."""

    oracle = workload.failure_oracle
    assert isinstance(oracle, ExceptionSignatureOracle)

    base = f"attempts[{attempt_index}]"

    matches_type = attempt.exception_type == oracle.exception_type

    matches_message = (
        oracle.message_contains is None
        or (
            attempt.exception_message is not None
            and oracle.message_contains in attempt.exception_message
        )
    )

    if not matches_type or not matches_message:
        _add_observation(
            observations,
            code="exception_evidence_mismatch",
            attempt_number=attempt.attempt,
            category="exception",
            severity="warning",
            message=(
                "The recorded failure does not contain enough matching "
                "exception evidence to confirm the configured signature."
            ),
            evidence=[
                _evidence(
                    f"{base}.exception_type",
                    "Observed exception type.",
                ),
                _evidence(
                    f"{base}.exception_message",
                    "Observed exception message.",
                ),
                _evidence(
                    "workload.failure_oracle",
                    "Configured exception signature.",
                ),
            ],
            details={
                "expected_exception_type": oracle.exception_type,
                "observed_exception_type": attempt.exception_type,
                "message_condition": oracle.message_contains,
            },
        )
        return

    _add_observation(
        observations,
        code="declared_exception_observed",
        attempt_number=attempt.attempt,
        category="exception",
        severity="error",
        message=(
            "The declared exception signature was observed during "
            "workload execution."
        ),
        evidence=[
            _evidence(
                f"{base}.exception_type",
                "Observed exception type.",
            ),
            _evidence(
                f"{base}.exception_message",
                "Observed exception message.",
            ),
            _evidence(
                f"{base}.reason",
                "Replay classification reason.",
            ),
            _evidence(
                "workload.failure_oracle",
                "Configured exception signature.",
            ),
        ],
        details={
            "exception_type": attempt.exception_type,
            "expected_exception_type": oracle.exception_type,
            "message_condition": oracle.message_contains,
        },
    )


def _diagnose_json_schema(
    workload: WorkloadSpec,
    attempt: ReplayAttempt,
    attempt_index: int,
    output: dict[str, Any],
    output_index: int,
    observations: list[DiagnosticObservation],
    hypotheses: list[DiagnosticHypothesis],
) -> None:
    """Analyze invalid JSON and JSON Schema validation failures."""

    oracle = workload.failure_oracle
    assert isinstance(oracle, JsonSchemaExpectationOracle)

    base = f"attempts[{attempt_index}].outputs[{output_index}]"
    content = output.get("content")

    if not isinstance(content, str):
        _add_observation(
            observations,
            code="schema_response_content_missing",
            attempt_number=attempt.attempt,
            category="schema",
            severity="error",
            message=(
                "The target response did not contain string content "
                "that could be validated against the JSON Schema."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Normalized response content.",
                ),
                _evidence(
                    f"attempts[{attempt_index}].reason",
                    "Replay failure reason.",
                ),
                _evidence(
                    "workload.failure_oracle.json_schema",
                    "Required JSON Schema.",
                ),
            ],
        )
        return

    try:
        instance = json.loads(content)
    except json.JSONDecodeError as exc:
        observation_code = "invalid_json_response"

        _add_observation(
            observations,
            code=observation_code,
            attempt_number=attempt.attempt,
            category="schema",
            severity="error",
            message=(
                "The response content is not syntactically valid JSON."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Response content that failed JSON parsing.",
                ),
                _evidence(
                    "workload.failure_oracle.json_schema",
                    "Declared JSON Schema.",
                ),
            ],
            details={
                "line": exc.lineno,
                "column": exc.colno,
                "parser_message": exc.msg,
                "response_sha256": _response_fingerprint(content),
                "response_length_characters": len(content),
            },
        )

        _add_hypothesis(
            hypotheses,
            code="json_format_adherence",
            statement=(
                "The generation may not have reliably followed the "
                "required JSON output format."
            ),
            attempt_number=attempt.attempt,
            observation_code=observation_code,
            limitations=[
                "The response alone does not establish whether the "
                "problem originated in prompt instructions, generation "
                "termination, model behavior, or response formatting.",
                "Provider finish-reason and structured-output metadata "
                "should be examined before attributing a cause.",
            ],
        )
        return

    validator_type = validator_for(oracle.json_schema)
    validator = validator_type(oracle.json_schema)

    try:
        validator.validate(instance)
    except JsonSchemaValidationError as exc:
        observation_code = "json_schema_violation"

        _add_observation(
            observations,
            code=observation_code,
            attempt_number=attempt.attempt,
            category="schema",
            severity="error",
            message=(
                "The response is valid JSON but violates the declared "
                "JSON Schema."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "JSON response that failed schema validation.",
                ),
                _evidence(
                    "workload.failure_oracle.json_schema",
                    "Declared JSON Schema.",
                ),
            ],
            details={
                "validation_message": exc.message,
                "instance_path": _format_json_path(exc.absolute_path),
                "schema_path": _format_json_path(
                    exc.absolute_schema_path
                ),
                "response_sha256": _response_fingerprint(content),
                "response_length_characters": len(content),
            },
        )

        _add_hypothesis(
            hypotheses,
            code="structured_output_contract_mismatch",
            statement=(
                "The generated structured response may not have "
                "sufficiently followed the required schema contract."
            ),
            attempt_number=attempt.attempt,
            observation_code=observation_code,
            limitations=[
                "The available evidence does not distinguish prompt "
                "alignment, model capability, decoding configuration, "
                "or schema design as the cause.",
                "A schema violation does not by itself establish "
                "a model defect.",
            ],
        )
        return

    _add_observation(
        observations,
        code="schema_evidence_inconsistency",
        attempt_number=attempt.attempt,
        category="schema",
        severity="warning",
        message=(
            "The recorded replay outcome is FAIL, but the captured response "
            "currently validates against the declared JSON Schema."
        ),
        evidence=[
            _evidence(
                f"{base}.content",
                "Captured response content.",
            ),
            _evidence(
                f"attempts[{attempt_index}].reason",
                "Recorded replay classification reason.",
            ),
            _evidence(
                "workload.failure_oracle.json_schema",
                "Declared JSON Schema.",
            ),
        ],
    )


def _diagnose_completion_integrity(
    workload: WorkloadSpec,
    attempt: ReplayAttempt,
    attempt_index: int,
    output: dict[str, Any],
    output_index: int,
    observations: list[DiagnosticObservation],
    hypotheses: list[DiagnosticHypothesis],
) -> None:
    """Analyze provider termination and task-level completion evidence."""

    oracle = workload.failure_oracle
    assert isinstance(oracle, CompletionIntegrityOracle)

    base = f"attempts[{attempt_index}].outputs[{output_index}]"
    finish_reason = output.get("finish_reason")

    if not isinstance(finish_reason, str) or not finish_reason.strip():
        _add_observation(
            observations,
            code="completion_metadata_missing",
            attempt_number=attempt.attempt,
            category="completion",
            severity="warning",
            message=(
                "The response does not provide a usable finish reason. "
                "Provider-level completion cannot be established."
            ),
            evidence=[
                _evidence(
                    f"{base}.finish_reason",
                    "Provider finish-reason metadata.",
                ),
                _evidence(
                    f"attempts[{attempt_index}].reason",
                    "Replay classification reason.",
                ),
            ],
        )
        return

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
        observation_code = "completion_truncated"

        _add_observation(
            observations,
            code=observation_code,
            attempt_number=attempt.attempt,
            category="completion",
            severity="error",
            message=(
                "The provider reported a configured generation-termination "
                "reason associated with truncation."
            ),
            evidence=[
                _evidence(
                    f"{base}.finish_reason",
                    "Provider finish-reason metadata.",
                ),
                _evidence(
                    f"{base}.content",
                    "Response content returned before termination.",
                ),
                _evidence(
                    "workload.failure_oracle.truncation_finish_reasons",
                    "Configured truncation finish reasons.",
                ),
            ],
            details={
                "observed_finish_reason": finish_reason,
                "configured_truncation_reasons": (
                    oracle.truncation_finish_reasons
                ),
                "response_length_characters": (
                    len(output["content"])
                    if isinstance(output.get("content"), str)
                    else None
                ),
            },
        )

        _add_hypothesis(
            hypotheses,
            code="generation_limit_reached",
            statement=(
                "Generation may have reached an output-token or "
                "provider-imposed generation limit."
            ),
            attempt_number=attempt.attempt,
            observation_code=observation_code,
            limitations=[
                "The finish reason does not disclose the effective "
                "output-token budget or context-window configuration.",
                "It does not establish why the generation limit was reached.",
            ],
        )
        return

    if normalized_reason not in accepted_reasons:
        _add_observation(
            observations,
            code="completion_reason_unrecognized",
            attempt_number=attempt.attempt,
            category="completion",
            severity="warning",
            message=(
                "The recorded finish reason is not recognized by the "
                "configured completion-integrity policy."
            ),
            evidence=[
                _evidence(
                    f"{base}.finish_reason",
                    "Provider finish-reason metadata.",
                ),
                _evidence(
                    "workload.failure_oracle",
                    "Configured completion-integrity policy.",
                ),
            ],
            details={
                "observed_finish_reason": finish_reason,
                "accepted_finish_reasons": (
                    oracle.accepted_finish_reasons
                ),
            },
        )
        return

    if not oracle.required_markers:
        _add_observation(
            observations,
            code="completion_evidence_inconsistency",
            attempt_number=attempt.attempt,
            category="completion",
            severity="warning",
            message=(
                "The recorded response has an accepted finish reason and "
                "no configured marker checks, but the replay classified "
                "it as a failure."
            ),
            evidence=[
                _evidence(
                    f"{base}.finish_reason",
                    "Provider finish-reason metadata.",
                ),
                _evidence(
                    f"attempts[{attempt_index}].reason",
                    "Replay classification reason.",
                ),
                _evidence(
                    "workload.failure_oracle",
                    "Configured completion-integrity policy.",
                ),
            ],
        )
        return

    content = output.get("content")

    if not isinstance(content, str):
        _add_observation(
            observations,
            code="completion_content_missing",
            attempt_number=attempt.attempt,
            category="completion",
            severity="warning",
            message=(
                "Required completion markers could not be examined "
                "because response content is missing or not a string."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Normalized response content.",
                ),
                _evidence(
                    "workload.failure_oracle.required_markers",
                    "Configured required completion markers.",
                ),
            ],
        )
        return

    missing_markers = [
        marker
        for marker in oracle.required_markers
        if marker not in content
    ]

    if not missing_markers:
        _add_observation(
            observations,
            code="completion_evidence_inconsistency",
            attempt_number=attempt.attempt,
            category="completion",
            severity="warning",
            message=(
                "The captured response has an accepted finish reason "
                "and all required markers, but the replay classified "
                "it as a failure."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Captured response content.",
                ),
                _evidence(
                    f"{base}.finish_reason",
                    "Provider finish-reason metadata.",
                ),
                _evidence(
                    f"attempts[{attempt_index}].reason",
                    "Replay classification reason.",
                ),
            ],
        )
        return

    observation_code = "required_completion_marker_missing"

    _add_observation(
        observations,
        code=observation_code,
        attempt_number=attempt.attempt,
        category="completion",
        severity="error",
        message=(
            "The provider returned an accepted finish reason, but the "
            "response did not contain every required completion marker."
        ),
        evidence=[
            _evidence(
                f"{base}.content",
                "Response content checked for completion markers.",
            ),
            _evidence(
                f"{base}.finish_reason",
                "Provider finish-reason metadata.",
            ),
            _evidence(
                "workload.failure_oracle.required_markers",
                "Required completion markers.",
            ),
        ],
        details={
            "observed_finish_reason": finish_reason,
            "missing_markers": missing_markers,
            "response_sha256": _response_fingerprint(content),
        },
    )

    _add_hypothesis(
        hypotheses,
        code="semantic_completion_contract_mismatch",
        statement=(
            "Generation may have stopped at a provider-accepted boundary "
            "without satisfying the task-level completion contract."
        ),
        attempt_number=attempt.attempt,
        observation_code=observation_code,
        limitations=[
            "A normal finish reason does not establish semantic "
            "completeness.",
            "The evidence does not distinguish early stopping, marker "
            "omission, or an overly restrictive completion contract.",
        ],
    )


def _diagnose_response_condition(
    workload: WorkloadSpec,
    attempt: ReplayAttempt,
    attempt_index: int,
    output: dict[str, Any],
    output_index: int,
    observations: list[DiagnosticObservation],
    hypotheses: list[DiagnosticHypothesis],
) -> None:
    """Analyze response signatures and expected-response violations."""

    oracle = workload.failure_oracle

    if not isinstance(
        oracle,
        (ResponseSignatureOracle, ResponseExpectationOracle),
    ):
        raise TypeError(
            "Response-condition diagnosis requires a response signature "
            "or response expectation oracle."
        )

    base = f"attempts[{attempt_index}].outputs[{output_index}]"
    content = output.get("content")
    if not isinstance(content, str):
        _add_observation(
            observations,
            code="response_content_unavailable",
            attempt_number=attempt.attempt,
            category="response",
            severity="warning",
            message=(
                "The target response does not contain string content "
                "that can be examined against the response oracle."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Normalized response content.",
                ),
                _evidence(
                    f"attempts[{attempt_index}].reason",
                    "Replay classification reason.",
                ),
            ],
        )
        return

    matched = (
        content == oracle.value
        if oracle.match == "equals"
        else oracle.value in content
    )

    if isinstance(oracle, ResponseSignatureOracle):
        if not matched:
            _add_observation(
                observations,
                code="response_signature_evidence_mismatch",
                attempt_number=attempt.attempt,
                category="response",
                severity="warning",
                message=(
                    "The recorded failure does not match the configured "
                    "bad-response signature when re-evaluated."
                ),
                evidence=[
                    _evidence(
                        f"{base}.content",
                        "Captured response content.",
                    ),
                    _evidence(
                        "workload.failure_oracle",
                        "Configured response signature.",
                    ),
                ],
            )
            return

        _add_observation(
            observations,
            code="known_bad_response_observed",
            attempt_number=attempt.attempt,
            category="response",
            severity="error",
            message=(
                "The response matched the configured known-bad "
                "response signature."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Response content matching the known-bad signature.",
                ),
                _evidence(
                    "workload.failure_oracle",
                    "Configured bad-response signature.",
                ),
            ],
            details={
                "match_type": oracle.match,
                "matched_value": oracle.value,
                "response_sha256": _response_fingerprint(content),
                "response_length_characters": len(content),
            },
        )
        return

    if isinstance(oracle, ResponseExpectationOracle):
        if matched:
            _add_observation(
                observations,
                code="response_expectation_evidence_mismatch",
                attempt_number=attempt.attempt,
                category="response",
                severity="warning",
                message=(
                    "The recorded failure does not match the configured "
                    "response expectation when re-evaluated."
                ),
                evidence=[
                    _evidence(
                        f"{base}.content",
                        "Captured response content.",
                    ),
                    _evidence(
                        "workload.failure_oracle",
                        "Configured response expectation.",
                    ),
                ],
            )
            return

        observation_code = "response_expectation_violated"

        _add_observation(
            observations,
            code=observation_code,
            attempt_number=attempt.attempt,
            category="response",
            severity="error",
            message=(
                "The generated response did not satisfy the configured "
                "response expectation."
            ),
            evidence=[
                _evidence(
                    f"{base}.content",
                    "Response content that violated the expectation.",
                ),
                _evidence(
                    "workload.failure_oracle",
                    "Configured response expectation.",
                ),
            ],
            details={
                "match_type": oracle.match,
                "expected_value": oracle.value,
                "response_sha256": _response_fingerprint(content),
                "response_length_characters": len(content),
            },
        )

        _add_hypothesis(
            hypotheses,
            code="response_contract_mismatch",
            statement=(
                "The generated response may not have followed the "
                "expected response constraint."
            ),
            attempt_number=attempt.attempt,
            observation_code=observation_code,
            limitations=[
                "The available evidence does not determine whether the "
                "cause is prompt ambiguity, model behavior, generation "
                "configuration, or an overly strict expectation.",
            ],
        )


def _diagnose_failed_attempt(
    workload: WorkloadSpec,
    attempt: ReplayAttempt,
    attempt_index: int,
    observations: list[DiagnosticObservation],
    hypotheses: list[DiagnosticHypothesis],
) -> None:
    """Apply the diagnostic rule for the workload's failure oracle."""

    oracle = workload.failure_oracle

    if isinstance(oracle, ExceptionSignatureOracle):
        _diagnose_exception(
            workload,
            attempt,
            attempt_index,
            observations,
        )
        return

    output, output_index = _response_output(
        attempt,
        oracle.request_id,
    )

    if output is None or output_index is None:
        _add_observation(
            observations,
            code="target_response_evidence_missing",
            attempt_number=attempt.attempt,
            category="replay",
            severity="warning",
            message=(
                "The replay was classified as a failure, but its captured "
                "outputs do not contain the response for the oracle target."
            ),
            evidence=[
                _evidence(
                    f"attempts[{attempt_index}].outputs",
                    "Captured outputs for the failed attempt.",
                ),
                _evidence(
                    f"attempts[{attempt_index}].reason",
                    "Replay classification reason.",
                ),
                _evidence(
                    "workload.failure_oracle",
                    "Configured response oracle.",
                ),
            ],
            details={"target_request_id": oracle.request_id},
        )
        return

    if isinstance(oracle, JsonSchemaExpectationOracle):
        _diagnose_json_schema(
            workload,
            attempt,
            attempt_index,
            output,
            output_index,
            observations,
            hypotheses,
        )
        return

    if isinstance(oracle, CompletionIntegrityOracle):
        _diagnose_completion_integrity(
            workload,
            attempt,
            attempt_index,
            output,
            output_index,
            observations,
            hypotheses,
        )
        return

    _diagnose_response_condition(
        workload,
        attempt,
        attempt_index,
        output,
        output_index,
        observations,
        hypotheses,
    )


def diagnose_failure(
    workload: WorkloadSpec,
    replay: ReplayReport,
) -> DiagnosisReport:
    """Diagnose a saved replay report using deterministic evidence rules.

    This function does not execute inference, modify the workload,
    or attempt to infer a definitive root cause from symptoms alone.
    """

    if workload.workload_id != replay.workload_id:
        raise ValueError(
            "The replay report workload ID does not match the workload."
        )

    if not replay.attempts:
        return DiagnosisReport(
            workload_id=workload.workload_id,
            diagnosis_status="insufficient_evidence",
            summary=(
                "No replay attempts are available for diagnosis."
            ),
            limitations=[
                "A replay report with at least one attempt is required."
            ],
        )

    expected_outcome = (
        ReplayOutcome.FAIL
        if any(
            attempt.outcome is ReplayOutcome.FAIL
            for attempt in replay.attempts
        )
        else (
            ReplayOutcome.INCONCLUSIVE
            if any(
                attempt.outcome is ReplayOutcome.INCONCLUSIVE
                for attempt in replay.attempts
            )
            else ReplayOutcome.PASS
        )
    )

    if replay.outcome is not expected_outcome:
        raise ValueError(
            "The replay report outcome is inconsistent with its attempts."
        )

    observations: list[DiagnosticObservation] = []
    hypotheses: list[DiagnosticHypothesis] = []

    limitations = [
        "Diagnosis is based on recorded workload and replay evidence only.",
        "Candidate hypotheses are not confirmed root causes.",
        "Provider metadata may not expose the internal reason for "
        "a model or runtime failure.",
    ]

    if replay.outcome is ReplayOutcome.PASS:
        return DiagnosisReport(
            workload_id=workload.workload_id,
            diagnosis_status="no_failure",
            summary=(
                "No target failure was observed in the recorded replay."
            ),
            observations=[
                DiagnosticObservation(
                    code="no_failure_observed",
                    category="replay",
                    severity="info",
                    message=(
                        "All recorded replay attempts passed the "
                        "declared failure oracle."
                    ),
                    evidence=[
                        _evidence(
                            "attempts",
                            "Recorded replay attempts.",
                        ),
                    ],
                    details={
                        "attempt_count": len(replay.attempts),
                        "pass_count": len(replay.attempts),
                    },
                )
            ],
            limitations=limitations,
        )

    if replay.outcome is ReplayOutcome.INCONCLUSIVE:
        for index, attempt in enumerate(replay.attempts):
            if attempt.outcome is not ReplayOutcome.INCONCLUSIVE:
                continue

            _add_observation(
                observations,
                code="replay_inconclusive",
                attempt_number=attempt.attempt,
                category="replay",
                severity="warning",
                message=attempt.reason,
                evidence=[
                    _evidence(
                        f"attempts[{index}].reason",
                        "Recorded reason for the inconclusive attempt.",
                    ),
                ],
                details={
                    "exception_type": attempt.exception_type,
                },
            )

        return DiagnosisReport(
            workload_id=workload.workload_id,
            diagnosis_status="insufficient_evidence",
            summary=(
                "The replay did not establish whether the target "
                "failure occurred. Additional evidence is required."
            ),
            observations=observations,
            limitations=limitations,
        )

    for index, attempt in enumerate(replay.attempts):
        if attempt.outcome is ReplayOutcome.FAIL:
            _diagnose_failed_attempt(
                workload,
                attempt,
                index,
                observations,
                hypotheses,
            )

        elif attempt.outcome is ReplayOutcome.INCONCLUSIVE:
            _add_observation(
                observations,
                code="additional_attempt_inconclusive",
                attempt_number=attempt.attempt,
                category="replay",
                severity="warning",
                message=(
                    "This attempt was inconclusive and was not treated "
                    "as a confirmed failure."
                ),
                evidence=[
                    _evidence(
                        f"attempts[{index}].reason",
                        "Recorded reason for the inconclusive attempt.",
                    ),
                ],
            )

    substantive_codes = {
        "declared_exception_observed",
        "known_bad_response_observed",
        "response_expectation_violated",
        "invalid_json_response",
        "json_schema_violation",
        "schema_response_content_missing",
        "completion_truncated",
        "required_completion_marker_missing",
    }

    has_substantive_evidence = any(
        observation.code in substantive_codes
        for observation in observations
    )

    diagnosis_status: Literal[
        "completed",
        "insufficient_evidence",
    ] = (
        "completed"
        if has_substantive_evidence
        else "insufficient_evidence"
    )

    if hypotheses:
        summary = (
            f"The target failure was reproduced in "
            f"{replay.reproduced_count} of {len(replay.attempts)} attempts. "
            f"{len(observations)} diagnostic observations and "
            f"{len(hypotheses)} candidate hypotheses were produced. "
            "The root cause has not been established."
        )
    elif has_substantive_evidence:
        summary = (
            f"The target failure was reproduced in "
            f"{replay.reproduced_count} of {len(replay.attempts)} attempts. "
            "The available evidence identifies the observed failure "
            "symptom, but does not support a specific causal hypothesis."
        )
    else:
        summary = (
            "A replay failure was recorded, but the captured evidence "
            "is insufficient to characterize it reliably."
        )

    if not hypotheses:
        limitations.append(
            "No causal hypothesis was emitted because the available "
            "evidence did not support a sufficiently specific explanation."
        )

    return DiagnosisReport(
        workload_id=workload.workload_id,
        diagnosis_status=diagnosis_status,
        summary=summary,
        observations=observations,
        hypotheses=hypotheses,
        limitations=limitations,
    )
