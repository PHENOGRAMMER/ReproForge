"""Deterministic analytics for repeated inference experiments."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from math import ceil
from statistics import mean, median, pstdev
from typing import Any

from pydantic import BaseModel, Field

from reproforge.core.models import (
    CompletionIntegrityOracle,
    JsonSchemaExpectationOracle,
    ResponseExpectationOracle,
    ResponseSignatureOracle,
    WorkloadSpec,
)
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayReport


class ExperimentConfiguration(BaseModel):
    """Non-secret configuration needed to interpret an experiment."""

    adapter: str
    model: str | None
    base_url: str | None
    seed: int | None
    repeat_count: int
    request_count: int
    analyzed_request_id: str
    request_parameters: dict[str, Any]
    input_sha256: str
    runtime_metadata: dict[str, Any] = Field(default_factory=dict)


class LatencyStatistics(BaseModel):
    """Descriptive statistics for replay durations, in seconds."""

    sample_count: int = Field(ge=1)
    mean_seconds: float
    median_seconds: float
    min_seconds: float
    max_seconds: float
    p95_seconds: float
    population_stddev_seconds: float


class ResponseVariant(BaseModel):
    """A response fingerprint and its occurrence count."""

    sha256: str
    occurrences: int = Field(ge=1)


class ResponseStatistics(BaseModel):
    """Exact response diversity for the configured oracle request."""

    request_id: str
    observed_response_count: int = Field(ge=0)
    missing_response_count: int = Field(ge=0)
    distinct_response_count: int = Field(ge=0)
    duplicate_observation_rate: float | None
    dominant_response_share: float | None
    first_response_match_rate: float | None
    variants: list[ResponseVariant]


class TokenUsageStatistics(BaseModel):
    """Aggregated token usage across measured replay attempts."""

    attempt_count: int = Field(ge=0)
    attempts_with_usage: int = Field(ge=0)
    attempts_without_usage: int = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    mean_prompt_tokens_per_measured_attempt: float | None
    mean_completion_tokens_per_measured_attempt: float | None
    mean_total_tokens_per_measured_attempt: float | None


class ExperimentAnalytics(BaseModel):
    """Machine-readable analysis of a repeated workload replay."""

    workload_id: str
    configuration: ExperimentConfiguration
    attempt_count: int = Field(ge=0)
    pass_count: int = Field(ge=0)
    fail_count: int = Field(ge=0)
    inconclusive_count: int = Field(ge=0)
    pass_rate: float | None
    failure_rate: float | None
    inconclusive_rate: float | None
    replay_latency: LatencyStatistics | None
    first_attempt_latency_seconds: float | None
    subsequent_attempt_latency: LatencyStatistics | None
    response: ResponseStatistics | None
    token_usage: TokenUsageStatistics
    warmup_count: int = Field(ge=0)
    warmup_latency: LatencyStatistics | None
    measured_latency: LatencyStatistics | None
    warmup_response: ResponseStatistics | None
    measured_response: ResponseStatistics | None
    warmup_token_usage: TokenUsageStatistics
    measured_token_usage: TokenUsageStatistics


def _runtime_metadata(target_config: dict[str, Any]) -> dict[str, Any]:
    """Keep only explicitly supplied, non-secret runtime metadata."""

    allowed_fields = {
        "runtime_name",
        "runtime_version",
        "context_length",
        "gpu_offload_layers",
        "cpu_threads",
        "evaluation_batch_size",
        "physical_batch_size",
        "max_concurrent_predictions",
        "quantization",
        "model_artifact_sha256",
        "gpu_allocation",
    }

    metadata = target_config.get("runtime_metadata")

    if not isinstance(metadata, dict):
        return {}

    return {
        key: value
        for key, value in metadata.items()
        if key in allowed_fields
        and (
            isinstance(value, (str, int, float, bool))
            or value is None
        )
    }

def _experiment_configuration(
    workload: WorkloadSpec,
) -> ExperimentConfiguration:
    """Capture comparison metadata without storing raw prompts or secrets."""

    oracle = workload.failure_oracle
    target_request_id = getattr(oracle, "request_id", None)

    request = next(
        (
            item
            for item in workload.requests
            if item.id == target_request_id
        ),
        workload.requests[0],
    )

    serialized_input = json.dumps(
        request.input,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )

    model = workload.target.config.get("model")
    base_url = workload.target.config.get("base_url")

    return ExperimentConfiguration(
        runtime_metadata=_runtime_metadata(workload.target.config),
        adapter=workload.target.adapter,
        model=model if isinstance(model, str) else None,
        base_url=base_url if isinstance(base_url, str) else None,
        seed=workload.execution.seed,
        repeat_count=workload.execution.repeat_count,
        request_count=len(workload.requests),
        analyzed_request_id=request.id,
        request_parameters=request.parameters,
        input_sha256=sha256(
            serialized_input.encode("utf-8")
        ).hexdigest(),
    )


def _latency_statistics(
    durations: list[float],
) -> LatencyStatistics | None:
    if not durations:
        return None

    ordered = sorted(durations)
    p95_index = max(0, ceil(0.95 * len(ordered)) - 1)

    return LatencyStatistics(
        sample_count=len(ordered),
        mean_seconds=mean(ordered),
        median_seconds=median(ordered),
        min_seconds=ordered[0],
        max_seconds=ordered[-1],
        p95_seconds=ordered[p95_index],
        population_stddev_seconds=pstdev(ordered),
    )


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None

    return value


def _token_usage_statistics(
    attempts: list[ReplayAttempt],
) -> TokenUsageStatistics:
    measured_attempts = 0
    total_prompt = 0
    total_completion = 0
    total_tokens = 0

    for attempt in attempts:
        attempt_prompt = 0
        attempt_completion = 0
        attempt_total = 0
        has_usage = False

        for output in attempt.outputs:
            usage = output.get("usage")
            if not isinstance(usage, dict):
                continue

            prompt = _token_count(usage.get("prompt_tokens"))
            completion = _token_count(usage.get("completion_tokens"))
            total = _token_count(usage.get("total_tokens"))

            if prompt is None and completion is None and total is None:
                continue

            has_usage = True
            attempt_prompt += prompt or 0
            attempt_completion += completion or 0
            attempt_total += (
                total
                if total is not None
                else (prompt or 0) + (completion or 0)
            )

        if has_usage:
            measured_attempts += 1
            total_prompt += attempt_prompt
            total_completion += attempt_completion
            total_tokens += attempt_total

    if measured_attempts:
        average_prompt = total_prompt / measured_attempts
        average_completion = total_completion / measured_attempts
        average_total = total_tokens / measured_attempts
    else:
        average_prompt = None
        average_completion = None
        average_total = None

    return TokenUsageStatistics(
        attempt_count=len(attempts),
        attempts_with_usage=measured_attempts,
        attempts_without_usage=len(attempts) - measured_attempts,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens,
        mean_prompt_tokens_per_measured_attempt=average_prompt,
        mean_completion_tokens_per_measured_attempt=average_completion,
        mean_total_tokens_per_measured_attempt=average_total,
    )


def _response_statistics(
    workload: WorkloadSpec,
    attempts: list[ReplayAttempt],
) -> ResponseStatistics | None:
    oracle = workload.failure_oracle

    if not isinstance(
        oracle,
        (
            ResponseSignatureOracle,
            ResponseExpectationOracle,
            JsonSchemaExpectationOracle,
            CompletionIntegrityOracle,
        ),
    ):
        return None

    contents: list[str] = []
    missing_count = 0

    for attempt in attempts:
        target_output = next(
            (
                output
                for output in attempt.outputs
                if output.get("request_id") == oracle.request_id
            ),
            None,
        )

        if target_output is None:
            missing_count += 1
            continue

        content = target_output.get("content")

        if not isinstance(content, str):
            missing_count += 1
            continue

        contents.append(content)

    if not contents:
        return ResponseStatistics(
            request_id=oracle.request_id,
            observed_response_count=0,
            missing_response_count=missing_count,
            distinct_response_count=0,
            duplicate_observation_rate=None,
            dominant_response_share=None,
            first_response_match_rate=None,
            variants=[],
        )

    fingerprints = [
        sha256(content.encode("utf-8")).hexdigest()
        for content in contents
    ]
    frequencies = Counter(fingerprints)
    distinct_count = len(frequencies)
    observed_count = len(contents)

    first_match_count = sum(
        content == contents[0] for content in contents
    )

    variants = [
        ResponseVariant(sha256=fingerprint, occurrences=count)
        for fingerprint, count in sorted(
            frequencies.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]

    return ResponseStatistics(
        request_id=oracle.request_id,
        observed_response_count=observed_count,
        missing_response_count=missing_count,
        distinct_response_count=distinct_count,
        duplicate_observation_rate=(
            observed_count - distinct_count
        ) / observed_count,
        dominant_response_share=max(frequencies.values()) / observed_count,
        first_response_match_rate=first_match_count / observed_count,
        variants=variants,
    )


def analyze_experiment(
    workload: WorkloadSpec,
    replay: ReplayReport,
    warmup_count: int = 1,
) -> ExperimentAnalytics:
    """Calculate full-run, warm-up and measured experiment statistics."""

    if workload.workload_id != replay.workload_id:
        raise ValueError(
            "The replay report workload ID does not match the workload."
        )

    if (
        isinstance(warmup_count, bool)
        or not isinstance(warmup_count, int)
        or warmup_count < 0
    ):
        raise ValueError("warmup_count must be a non-negative integer.")

    attempts = replay.attempts
    attempt_count = len(attempts)

    if warmup_count > attempt_count:
        raise ValueError(
            "warmup_count cannot exceed the number of replay attempts."
        )

    warmup_attempts = attempts[:warmup_count]
    measured_attempts = attempts[warmup_count:]

    pass_count = sum(
        attempt.outcome is ReplayOutcome.PASS for attempt in attempts
    )
    fail_count = sum(
        attempt.outcome is ReplayOutcome.FAIL for attempt in attempts
    )
    inconclusive_count = sum(
        attempt.outcome is ReplayOutcome.INCONCLUSIVE for attempt in attempts
    )

    if attempt_count:
        pass_rate = pass_count / attempt_count
        failure_rate = fail_count / attempt_count
        inconclusive_rate = inconclusive_count / attempt_count
    else:
        pass_rate = None
        failure_rate = None
        inconclusive_rate = None

    durations = [attempt.duration_seconds for attempt in attempts]
    warmup_durations = [
        attempt.duration_seconds for attempt in warmup_attempts
    ]
    measured_durations = [
        attempt.duration_seconds for attempt in measured_attempts
    ]

    return ExperimentAnalytics(
        workload_id=workload.workload_id,
        configuration=_experiment_configuration(workload),
        attempt_count=attempt_count,
        pass_count=pass_count,
        fail_count=fail_count,
        inconclusive_count=inconclusive_count,
        pass_rate=pass_rate,
        failure_rate=failure_rate,
        inconclusive_rate=inconclusive_rate,
        replay_latency=_latency_statistics(durations),
        first_attempt_latency_seconds=(
            durations[0] if durations else None
        ),
        # Retain the original metric for compatibility.
        subsequent_attempt_latency=_latency_statistics(durations[1:]),
        response=_response_statistics(workload, attempts),
        token_usage=_token_usage_statistics(attempts),
        warmup_count=warmup_count,
        warmup_latency=_latency_statistics(warmup_durations),
        measured_latency=_latency_statistics(measured_durations),
        warmup_response=_response_statistics(
            workload,
            warmup_attempts,
        ),
        measured_response=_response_statistics(
            workload,
            measured_attempts,
        ),
        warmup_token_usage=_token_usage_statistics(warmup_attempts),
        measured_token_usage=_token_usage_statistics(measured_attempts),
    )