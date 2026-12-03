"""Comparison of previously generated ReproForge experiment reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_analysis_report(path: Path) -> dict[str, Any]:
    """Load an analytics report without rerunning inference."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read analysis report {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Analysis report must be a JSON object: {path}")

    analytics = payload.get("analytics")
    replay = payload.get("replay_report")

    if not isinstance(analytics, dict) or not isinstance(replay, dict):
        raise ValueError(
            f"Invalid analysis report structure: {path}. "
            "Expected replay_report and analytics objects."
        )

    configuration = analytics.get("configuration")

    if not isinstance(configuration, dict):
        raise ValueError(
            f"Analysis report {path} has no experiment configuration. "
            "Regenerate it with the current reproforge analyze command."
        )

    if not isinstance(analytics.get("workload_id"), str):
        raise ValueError(f"Analysis report has no valid workload ID: {path}")

    return payload


def _metric(
    left: Any,
    right: Any,
) -> dict[str, float | None]:
    """Compare two numeric values."""

    left_value = left if isinstance(left, (int, float)) else None
    right_value = right if isinstance(right, (int, float)) else None

    if left_value is None or right_value is None:
        return {
            "left": left_value,
            "right": right_value,
            "absolute_change": None,
            "relative_change_percent": None,
        }

    difference = right_value - left_value

    relative_change = (
        difference / left_value * 100
        if left_value != 0
        else None
    )

    return {
        "left": float(left_value),
        "right": float(right_value),
        "absolute_change": float(difference),
        "relative_change_percent": (
            float(relative_change) if relative_change is not None else None
        ),
    }


def _nested(
    payload: dict[str, Any],
    *keys: str,
) -> Any:
    current: Any = payload

    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)

    return current


def _configuration_differences(
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    fields = (
        "adapter",
        "model",
        "base_url",
        "seed",
        "repeat_count",
        "request_count",
        "analyzed_request_id",
        "request_parameters",
        "input_sha256",
        "runtime_metadata",
    )

    return {
        field: {
            "left": left.get(field),
            "right": right.get(field),
        }
        for field in fields
        if left.get(field) != right.get(field)
    }


def _response_comparison(
    left: dict[str, Any],
    right: dict[str, Any],
    response_key: str = "response",
) -> dict[str, Any] | None:

    left_response = left.get(response_key)
    right_response = right.get(response_key)

    if not isinstance(left_response, dict) or not isinstance(right_response, dict):
        return None

    left_variants = {
        item["sha256"]
        for item in left_response.get("variants", [])
        if isinstance(item, dict) and isinstance(item.get("sha256"), str)
    }
    right_variants = {
        item["sha256"]
        for item in right_response.get("variants", [])
        if isinstance(item, dict) and isinstance(item.get("sha256"), str)
    }

    union = left_variants | right_variants
    intersection = left_variants & right_variants

    return {
        "left_distinct_response_count": left_response.get(
            "distinct_response_count"
        ),
        "right_distinct_response_count": right_response.get(
            "distinct_response_count"
        ),
        "shared_exact_response_count": len(intersection),
        "response_variant_jaccard_similarity": (
            len(intersection) / len(union) if union else None
        ),
        "exact_response_sets_identical": left_variants == right_variants,
    }


def compare_analysis_reports(
    left_report: dict[str, Any],
    right_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare two saved analytics reports without running inference."""

    left = left_report.get("analytics")
    right = right_report.get("analytics")

    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("Both reports must contain analytics objects.")

    left_config = left.get("configuration")
    right_config = right.get("configuration")

    if not isinstance(left_config, dict) or not isinstance(right_config, dict):
        raise ValueError("Both reports must contain experiment configuration.")

    left_workload_id = left.get("workload_id")
    right_workload_id = right.get("workload_id")

    left_replay = left_report.get("replay_report")
    right_replay = right_report.get("replay_report")

    if not isinstance(left_replay, dict) or not isinstance(right_replay, dict):
        raise ValueError("Both reports must contain replay evidence.")




    metric_pairs = {
        "pass_rate": (left.get("pass_rate"), right.get("pass_rate")),
        "failure_rate": (
            left.get("failure_rate"),
            right.get("failure_rate"),
        ),
        "inconclusive_rate": (
            left.get("inconclusive_rate"),
            right.get("inconclusive_rate"),
        ),
        "mean_latency_seconds": (
            _nested(left, "replay_latency", "mean_seconds"),
            _nested(right, "replay_latency", "mean_seconds"),
        ),
        "median_latency_seconds": (
            _nested(left, "replay_latency", "median_seconds"),
            _nested(right, "replay_latency", "median_seconds"),
        ),
        "p95_latency_seconds": (
            _nested(left, "replay_latency", "p95_seconds"),
            _nested(right, "replay_latency", "p95_seconds"),
        ),
        "mean_completion_tokens": (
            _nested(
                left,
                "token_usage",
                "mean_completion_tokens_per_measured_attempt",
            ),
            _nested(
                right,
                "token_usage",
                "mean_completion_tokens_per_measured_attempt",
            ),
        ),
        "mean_total_tokens": (
            _nested(
                left,
                "token_usage",
                "mean_total_tokens_per_measured_attempt",
            ),
            _nested(
                right,
                "token_usage",
                "mean_total_tokens_per_measured_attempt",
            ),
        ),
        "distinct_response_count": (
            _nested(left, "response", "distinct_response_count"),
            _nested(right, "response", "distinct_response_count"),
        ),
        "dominant_response_share": (
            _nested(left, "response", "dominant_response_share"),
            _nested(right, "response", "dominant_response_share"),
        ),
    }
    measured_metric_pairs = {
        "measured_attempt_count": (
            _nested(left, "measured_latency", "sample_count"),
            _nested(right, "measured_latency", "sample_count"),
        ),
        "mean_latency_seconds": (
            _nested(left, "measured_latency", "mean_seconds"),
            _nested(right, "measured_latency", "mean_seconds"),
        ),
        "median_latency_seconds": (
            _nested(left, "measured_latency", "median_seconds"),
            _nested(right, "measured_latency", "median_seconds"),
        ),
        "p95_latency_seconds": (
            _nested(left, "measured_latency", "p95_seconds"),
            _nested(right, "measured_latency", "p95_seconds"),
        ),
        "population_stddev_latency_seconds": (
            _nested(left, "measured_latency", "population_stddev_seconds"),
            _nested(right, "measured_latency", "population_stddev_seconds"),
        ),
        "mean_completion_tokens": (
            _nested(
                left,
                "measured_token_usage",
                "mean_completion_tokens_per_measured_attempt",
            ),
            _nested(
                right,
                "measured_token_usage",
                "mean_completion_tokens_per_measured_attempt",
            ),
        ),
        "mean_total_tokens": (
            _nested(
                left,
                "measured_token_usage",
                "mean_total_tokens_per_measured_attempt",
            ),
            _nested(
                right,
                "measured_token_usage",
                "mean_total_tokens_per_measured_attempt",
            ),
        ),
        "distinct_response_count": (
            _nested(left, "measured_response", "distinct_response_count"),
            _nested(right, "measured_response", "distinct_response_count"),
        ),
        "dominant_response_share": (
            _nested(left, "measured_response", "dominant_response_share"),
            _nested(right, "measured_response", "dominant_response_share"),
        ),
    }

    warmup_metric_pairs = {
        "warmup_attempt_count": (
            _nested(left, "warmup_latency", "sample_count"),
            _nested(right, "warmup_latency", "sample_count"),
        ),
        "mean_latency_seconds": (
            _nested(left, "warmup_latency", "mean_seconds"),
            _nested(right, "warmup_latency", "mean_seconds"),
        ),
        "median_latency_seconds": (
            _nested(left, "warmup_latency", "median_seconds"),
            _nested(right, "warmup_latency", "median_seconds"),
        ),
        "p95_latency_seconds": (
            _nested(left, "warmup_latency", "p95_seconds"),
            _nested(right, "warmup_latency", "p95_seconds"),
        ),
        "distinct_response_count": (
            _nested(left, "warmup_response", "distinct_response_count"),
            _nested(right, "warmup_response", "distinct_response_count"),
        ),
    }

    differences = _configuration_differences(left_config, right_config)

    same_adapter = (
        left_config.get("adapter") == right_config.get("adapter")
    )
    same_endpoint = (
        left_config.get("base_url") == right_config.get("base_url")
    )
    same_backend = same_adapter and same_endpoint
    same_model = left_config.get("model") == right_config.get("model")
    left_runtime = left_config.get("runtime_metadata")
    right_runtime = right_config.get("runtime_metadata")
    left_artifact_hash = (
        left_runtime.get("model_artifact_sha256")
        if isinstance(left_runtime, dict)
        else None
    )
    right_artifact_hash = (
        right_runtime.get("model_artifact_sha256")
        if isinstance(right_runtime, dict)
        else None
    )
    same_model_artifact = (
        left_artifact_hash == right_artifact_hash
        if isinstance(left_artifact_hash, str)
        and isinstance(right_artifact_hash, str)
        else None
    )
    same_runtime_metadata = (
        left_runtime == right_runtime
        if isinstance(left_runtime, dict)
        and isinstance(right_runtime, dict)
        and left_runtime
        and right_runtime
        else None
    )
    same_input = left_config.get("input_sha256") == right_config.get(
        "input_sha256"
    )
    same_parameters = left_config.get(
        "request_parameters"
    ) == right_config.get("request_parameters")
    same_seed = left_config.get("seed") == right_config.get("seed")
    left_warmup_count = left.get("warmup_count")
    right_warmup_count = right.get("warmup_count")
    same_warmup_policy = (
        left_warmup_count == right_warmup_count
        if isinstance(left_warmup_count, int)
        and not isinstance(left_warmup_count, bool)
        and isinstance(right_warmup_count, int)
        and not isinstance(right_warmup_count, bool)
        else None
    )

    return {
        "experiment_a": {
            "workload_id": left_workload_id,
            "outcome": left_replay.get("outcome"),
            "attempt_count": left.get("attempt_count"),
        },
        "experiment_b": {
            "workload_id": right_workload_id,
            "outcome": right_replay.get("outcome"),
            "attempt_count": right.get("attempt_count"),
        },
        "comparability": {
            "same_backend": same_backend,
            "same_adapter": same_adapter,
            "same_endpoint": same_endpoint,
            "same_model": same_model,
            "same_model_identifier": same_model,
            "same_model_artifact": same_model_artifact,
            "same_runtime_metadata": same_runtime_metadata,
            "same_input": same_input,
            "same_sampling_parameters": same_parameters,
            "same_seed": same_seed,
            "same_warmup_policy": same_warmup_policy,
            "warmup_counts": {
                "left": left_warmup_count,
                "right": right_warmup_count,
            },
            "differences": differences,
        },
        "metric_comparison": {
            name: _metric(left_value, right_value)
            for name, (left_value, right_value) in metric_pairs.items()
        },
        "measured_metric_comparison": {
            name: _metric(left_value, right_value)
            for name, (left_value, right_value) in measured_metric_pairs.items()
        },
        "warmup_metric_comparison": {
            name: _metric(left_value, right_value)
            for name, (left_value, right_value) in warmup_metric_pairs.items()
        },
        "response_comparison": _response_comparison(left, right),
        "measured_response_comparison": _response_comparison(
            left,
            right,
            response_key="measured_response",
        ),
        "warmup_response_comparison": _response_comparison(
            left,
            right,
            response_key="warmup_response",
        ),
        "interpretation_note": (
            "metric_comparison contains statistics across all attempts. "
            "measured_metric_comparison excludes the configured warm-up "
            "attempts and should be used for steady-state performance "
            "comparisons. warmup_metric_comparison reports excluded "
            "initial attempts separately. Exact response identity uses "
            "SHA-256 fingerprints; different hashes establish different "
            "strings, not necessarily different semantic meaning. "
            "Model identifiers do not prove model artifact identity. "
            "A model artifact comparison is available only when both "
            "reports provide model_artifact_sha256. Configuration "
            "differences should be considered before attributing a change "
            "to any single parameter."
        ),
    }
