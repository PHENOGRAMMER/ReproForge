"""Sequential workload replay engine."""

from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reproforge.adapters.base import InferenceAdapter
from reproforge.adapters.openai_compatible import OpenAICompatibleAdapter
from reproforge.adapters.synthetic import SyntheticAdapter
from reproforge.core.models import (
    CompletionIntegrityOracle,
    ExceptionSignatureOracle,
    JsonSchemaExpectationOracle,
    ResponseExpectationOracle,
    ResponseSignatureOracle,
    WorkloadSpec,
)
from reproforge.core.oracle import (
    OracleEvaluation,
    ReplayOutcome,
    evaluate_exception_oracle,
    evaluate_response_oracle,
)


class ReplayAttempt(BaseModel):
    """Evidence and classification from one workload execution."""

    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=1)
    outcome: ReplayOutcome
    started_at: datetime
    duration_seconds: float = Field(ge=0)
    outputs: list[dict[str, Any]] = Field(default_factory=list)
    exception_type: str | None = None
    exception_message: str | None = None
    reason: str


class ReplayReport(BaseModel):
    """Aggregated result from all configured replay attempts."""

    model_config = ConfigDict(extra="forbid")

    workload_id: str
    outcome: ReplayOutcome
    attempts: list[ReplayAttempt]

    @property
    def reproduced_count(self) -> int:
        """Number of attempts that reproduced the target failure."""
        return sum(
            attempt.outcome == ReplayOutcome.FAIL
            for attempt in self.attempts
        )


class ReplayEngine:
    """Executes validated workloads using explicitly supported adapters."""

    def replay(self, workload: WorkloadSpec) -> ReplayReport:
        """Execute the workload repeat_count times with fresh adapter state."""

        attempts = [
            self.replay_attempt(workload, attempt_number)
            for attempt_number in range(
                1,
                workload.execution.repeat_count + 1,
            )
        ]

        if any(item.outcome == ReplayOutcome.FAIL for item in attempts):
            overall_outcome = ReplayOutcome.FAIL
        elif any(
            item.outcome == ReplayOutcome.INCONCLUSIVE for item in attempts
        ):
            overall_outcome = ReplayOutcome.INCONCLUSIVE
        else:
            overall_outcome = ReplayOutcome.PASS

        return ReplayReport(
            workload_id=workload.workload_id,
            outcome=overall_outcome,
            attempts=attempts,
        )

    def _create_adapter(self, workload: WorkloadSpec, attempt_number: int,) -> InferenceAdapter:
        """Create an adapter from the explicit adapter allow-list."""

        if workload.target.adapter == "synthetic":
            return SyntheticAdapter(
                config=workload.target.config,
                attempt_number=attempt_number,
            )

        if workload.target.adapter == "openai_compatible":
            return OpenAICompatibleAdapter(workload.target.config, seed=workload.execution.seed)

        raise ValueError(
            f"Unsupported adapter {workload.target.adapter!r}. "
            "Supported adapters: synthetic, openai_compatible."
        )

    def replay_attempt(
        self,
        workload: WorkloadSpec,
        attempt_number: int,
    ) -> ReplayAttempt:
        """Execute exactly one replay using the supplied one-based attempt number.

        The caller is responsible for incrementing the attempt number
        throughout an adaptive replay sequence.
        """

        if (
            isinstance(attempt_number, bool)
            or not isinstance(attempt_number, int)
            or attempt_number < 1
        ):
            raise ValueError(
                "attempt_number must be a positive integer."
            )

        return self._replay_once(workload, attempt_number)

    def _replay_once(
        self,
        workload: WorkloadSpec,
        attempt_number: int,
    ) -> ReplayAttempt:
        """Run one sequential replay and capture its outcome."""

        started_at = datetime.now(UTC)
        start_clock = perf_counter()
        outputs: list[dict[str, Any]] = []
        adapter: InferenceAdapter | None = None

        def elapsed() -> float:
            return perf_counter() - start_clock

        try:
            adapter = self._create_adapter(workload, attempt_number)

            for request in workload.requests:
                if elapsed() >= workload.execution.timeout_seconds:
                    return self._inconclusive_attempt(
                        attempt_number,
                        started_at,
                        elapsed(),
                        outputs,
                        "Replay deadline exceeded before the next request.",
                    )

                try:
                    output = adapter.execute(request)
                except Exception as exception:
                    duration = elapsed()

                    if duration >= workload.execution.timeout_seconds:
                        return self._inconclusive_attempt(
                            attempt_number,
                            started_at,
                            duration,
                            outputs,
                            "Replay exceeded its deadline while executing a request.",
                            exception,
                        )

                    oracle = workload.failure_oracle

                    if isinstance(oracle, ExceptionSignatureOracle):
                        evaluation = evaluate_exception_oracle(
                            oracle,
                            exception,
                        )
                        return self._evaluated_attempt(
                            attempt_number,
                            started_at,
                            duration,
                            outputs,
                            evaluation,
                            exception,
                        )

                    return self._inconclusive_attempt(
                        attempt_number,
                        started_at,
                        duration,
                        outputs,
                        (
                            "The response oracle could not be evaluated "
                            f"because request {request.id!r} raised an exception."
                        ),
                        exception,
                    )

                outputs.append(output)

                if elapsed() >= workload.execution.timeout_seconds:
                    return self._inconclusive_attempt(
                        attempt_number,
                        started_at,
                        elapsed(),
                        outputs,
                        "Replay exceeded its deadline after a request completed.",
                    )

                oracle = workload.failure_oracle

                if (
                    isinstance(
                        oracle,
                        (
                            ResponseSignatureOracle,
                            ResponseExpectationOracle,
                            JsonSchemaExpectationOracle,
                            CompletionIntegrityOracle,
                        ),
                    )
                    and request.id == oracle.request_id
                ):
                    evaluation = evaluate_response_oracle(oracle, output)

                    return self._evaluated_attempt(
                        attempt_number,
                        started_at,
                        elapsed(),
                        outputs,
                        evaluation,
                    )

        except Exception as exception:
            return self._inconclusive_attempt(
                attempt_number,
                started_at,
                elapsed(),
                outputs,
                f"Adapter or replay setup error: {exception}",
                exception,
            )

        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    # A cleanup error must not change the failure-oracle result.
                    pass

        if isinstance(
            workload.failure_oracle,
            (
                ResponseSignatureOracle,
                ResponseExpectationOracle,
                JsonSchemaExpectationOracle,
                CompletionIntegrityOracle,
            ),
        ):
            return self._inconclusive_attempt(
                attempt_number,
                started_at,
                elapsed(),
                outputs,
                (
                    "The response oracle target request was not reached "
                    "during replay."
                ),
            )

        evaluation = evaluate_exception_oracle(
            workload.failure_oracle,
            None,
        )

        return self._evaluated_attempt(
            attempt_number,
            started_at,
            elapsed(),
            outputs,
            evaluation,
        )

    @staticmethod
    def _evaluated_attempt(
        attempt_number: int,
        started_at: datetime,
        duration: float,
        outputs: list[dict[str, Any]],
        evaluation: OracleEvaluation,
        exception: Exception | None = None,
    ) -> ReplayAttempt:
        """Build an attempt from a completed oracle evaluation."""

        return ReplayAttempt(
            attempt=attempt_number,
            outcome=evaluation.outcome,
            started_at=started_at,
            duration_seconds=duration,
            outputs=outputs,
            exception_type=type(exception).__name__ if exception else None,
            exception_message=str(exception) if exception else None,
            reason=evaluation.reason,
        )

    @staticmethod
    def _inconclusive_attempt(
        attempt_number: int,
        started_at: datetime,
        duration: float,
        outputs: list[dict[str, Any]],
        reason: str,
        exception: Exception | None = None,
    ) -> ReplayAttempt:
        """Build an inconclusive replay result."""

        return ReplayAttempt(
            attempt=attempt_number,
            outcome=ReplayOutcome.INCONCLUSIVE,
            started_at=started_at,
            duration_seconds=duration,
            outputs=outputs,
            exception_type=type(exception).__name__ if exception else None,
            exception_message=str(exception) if exception else None,
            reason=reason,
        )
