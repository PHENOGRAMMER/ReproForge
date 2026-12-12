"""Validated workload models for ReproForge specification v1."""

from typing import Annotated, Any, Literal

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field, model_validator


class WorkloadModel(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class TargetSpec(WorkloadModel):
    """Execution adapter and adapter-specific configuration."""

    adapter: str = Field(
        min_length=1,
        pattern=r"^[a-z][a-z0-9_]*$",
    )
    config: dict[str, Any] = Field(default_factory=dict)


class ExecutionSpec(WorkloadModel):
    """Controls for a workload replay."""

    seed: int | None
    timeout_seconds: float = Field(gt=0)
    repeat_count: int = Field(ge=1)


class RequestSpec(WorkloadModel):
    """One ordered inference request."""

    id: str = Field(min_length=1, max_length=128)
    input: dict[str, Any]
    parameters: dict[str, Any] = Field(default_factory=dict)


class ExceptionSignatureOracle(WorkloadModel):
    """Declarative oracle matching an expected exception signature."""

    kind: Literal["exception_signature"]
    exception_type: str = Field(min_length=1)
    message_contains: str | None = None


class ResponseSignatureOracle(WorkloadModel):
    """A known bad response pattern whose presence reproduces a failure."""

    kind: Literal["response_signature"]
    request_id: str = Field(min_length=1, max_length=128)
    match: Literal["equals", "contains"]
    value: str = Field(min_length=1)


class ResponseExpectationOracle(WorkloadModel):
    """An expected response condition whose violation reproduces a failure."""

    kind: Literal["response_expectation"]
    request_id: str = Field(min_length=1, max_length=128)
    match: Literal["equals", "contains"]
    value: str = Field(min_length=1)


class CompletionIntegrityOracle(WorkloadModel):
    """Validate generation termination and required completion markers."""

    kind: Literal["completion_integrity"]
    request_id: str = Field(min_length=1, max_length=128)

    accepted_finish_reasons: list[str] = Field(
        default_factory=lambda: ["stop"],
        min_length=1,
    )
    truncation_finish_reasons: list[str] = Field(
        default_factory=lambda: ["length"],
        min_length=1,
    )

    required_markers: list[str] = Field(default_factory=list)
    require_finish_reason: bool = True

    @model_validator(mode="after")
    def validate_completion_contract(self) -> "CompletionIntegrityOracle":
        for field_name, values in (
            ("accepted_finish_reasons", self.accepted_finish_reasons),
            ("truncation_finish_reasons", self.truncation_finish_reasons),
        ):
            if any(not value.strip() for value in values):
                raise ValueError(
                    f"{field_name} entries must be non-empty strings"
                )

            normalized = [value.casefold() for value in values]

            if len(normalized) != len(set(normalized)):
                raise ValueError(
                    f"{field_name} must not contain duplicate values"
                )

        accepted = {
            value.casefold()
            for value in self.accepted_finish_reasons
        }
        truncated = {
            value.casefold()
            for value in self.truncation_finish_reasons
        }

        if accepted.intersection(truncated):
            raise ValueError(
                "accepted_finish_reasons and "
                "truncation_finish_reasons must not overlap"
            )

        if any(not marker.strip() for marker in self.required_markers):
            raise ValueError(
                "required_markers entries must be non-empty strings"
            )

        if len(self.required_markers) != len(set(self.required_markers)):
            raise ValueError(
                "required_markers must not contain duplicates"
            )

        if not self.require_finish_reason and not self.required_markers:
            raise ValueError(
                "At least one required marker is needed when "
                "require_finish_reason is false"
            )

        return self


class JsonSchemaExpectationOracle(WorkloadModel):
    """Require response content to be valid JSON matching a schema."""

    kind: Literal["json_schema_expectation"]
    request_id: str = Field(min_length=1, max_length=128)
    json_schema: dict[str, Any]

    @model_validator(mode="after")
    def validate_json_schema(self) -> "JsonSchemaExpectationOracle":
        validator_type = validator_for(self.json_schema)

        try:
            validator_type.check_schema(self.json_schema)
        except SchemaError as exc:
            raise ValueError(
                f"json_schema is not a valid JSON Schema: {exc.message}"
            ) from exc

        return self


FailureOracle = Annotated[
    ExceptionSignatureOracle
    | ResponseSignatureOracle
    | ResponseExpectationOracle
    | CompletionIntegrityOracle
    | JsonSchemaExpectationOracle,
    Field(discriminator="kind"),
]


class MinimizationSpec(WorkloadModel):
    """Controls which workload units may be reduced and failure preservation."""

    enabled: bool
    reduction_units: list[Literal["requests"]] = Field(min_length=1)
    preserve_order: bool

    # Backward-compatible defaults: one observed failure is sufficient.
    minimum_failure_count: int = Field(default=1, ge=1)
    minimum_failure_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    wilson_confidence_level: float = Field(
        default=0.95,
        gt=0.0,
        lt=1.0,
    )

    minimum_wilson_lower_bound: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_reduction_rules(self) -> "MinimizationSpec":
        if self.enabled and "requests" not in self.reduction_units:
            raise ValueError(
                "request-level minimisation must include 'requests' in reduction_units"
            )

        if not self.preserve_order:
            raise ValueError("v1 requires preserve_order=true")

        return self


class WorkloadSpec(WorkloadModel):
    """Complete, validated ReproForge workload specification."""

    schema_version: Literal["1.0"]
    workload_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    description: str = Field(min_length=1)
    target: TargetSpec
    execution: ExecutionSpec
    requests: list[RequestSpec] = Field(min_length=1)
    failure_oracle: FailureOracle
    minimization: MinimizationSpec

    @model_validator(mode="after")
    def validate_workload_constraints(self) -> "WorkloadSpec":
        request_ids = [request.id for request in self.requests]

        if len(request_ids) != len(set(request_ids)):
            raise ValueError("request IDs must be unique within a workload")

        if isinstance(
            self.failure_oracle,
            (
                ResponseSignatureOracle,
                ResponseExpectationOracle,
                CompletionIntegrityOracle,
                JsonSchemaExpectationOracle,
            ),
        ):
            if self.failure_oracle.request_id not in request_ids:
                raise ValueError(
                    "response oracle request_id must reference a request "
                    "in the workload"
                )

        if self.minimization.minimum_failure_count > self.execution.repeat_count:
            raise ValueError(
                "minimization.minimum_failure_count cannot exceed "
                "execution.repeat_count"
            )

        return self
