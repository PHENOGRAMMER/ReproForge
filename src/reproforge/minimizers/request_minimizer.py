from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from reproforge.core.models import (
    CompletionIntegrityOracle,
    JsonSchemaExpectationOracle,
    RequestSpec,
    ResponseExpectationOracle,
    ResponseSignatureOracle,
    WorkloadSpec,
)
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine, ReplayReport
from reproforge.core.statistics import (
    WilsonScoreInterval,
    wilson_score_interval,
)


class ReplayRunner(Protocol):
    def replay(self, workload: WorkloadSpec) -> ReplayReport: ...


class MinimizationStep(BaseModel):
    candidate_index: int = Field(ge=1)
    strategy: Literal["remove_chunk", "keep_chunk"]
    removed_request_ids: list[str]
    candidate_request_ids: list[str]
    outcome: ReplayOutcome
    failure_count: int = Field(ge=0)
    attempt_count: int = Field(ge=1)
    failure_rate: float = Field(ge=0.0, le=1.0)
    wilson_interval: WilsonScoreInterval
    accepted: bool


class MinimizationReport(BaseModel):
    workload_id: str
    status: Literal["not_reproduced", "completed"]
    original_replay_report: ReplayReport
    original_outcome: ReplayOutcome
    final_outcome: ReplayOutcome

    minimum_failure_count: int = Field(ge=1)
    minimum_failure_rate: float = Field(ge=0.0, le=1.0)

    wilson_confidence_level: float = Field(
        gt=0.0,
        lt=1.0,
    )
    minimum_wilson_lower_bound: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    original_wilson_interval: WilsonScoreInterval
    final_wilson_interval: WilsonScoreInterval

    original_failure_count: int = Field(ge=0)
    original_attempt_count: int = Field(ge=1)
    original_failure_rate: float = Field(ge=0.0, le=1.0)

    final_failure_count: int = Field(ge=0)
    final_attempt_count: int = Field(ge=1)
    final_failure_rate: float = Field(ge=0.0, le=1.0)

    original_request_ids: list[str]
    minimized_request_ids: list[str]
    original_request_count: int
    minimized_request_count: int
    replay_count: int
    is_1_minimal: bool
    reason: str
    steps: list[MinimizationStep]
    minimized_workload: WorkloadSpec


class RequestMinimizer:
    """Minimise ordered requests while preserving the declared failure."""

    def __init__(self, replay_engine: ReplayRunner | None = None) -> None:
        self._replay_engine = replay_engine or ReplayEngine()

    @staticmethod
    def _failure_statistics(
        report: ReplayReport,
    ) -> tuple[int, int, float]:
        """Return failure count, attempt count, and observed failure rate."""

        attempt_count = len(report.attempts)

        if attempt_count == 0:
            raise ValueError(
                "Replay report must contain at least one attempt."
            )

        failure_count = sum(
            attempt.outcome is ReplayOutcome.FAIL
            for attempt in report.attempts
        )

        failure_rate = failure_count / attempt_count

        return failure_count, attempt_count, failure_rate

    @classmethod
    def _wilson_interval(
        cls,
        report: ReplayReport,
        workload: WorkloadSpec,
    ) -> WilsonScoreInterval:
        """Calculate the Wilson interval for a replay report."""

        failure_count, attempt_count, _ = cls._failure_statistics(report)

        return wilson_score_interval(
            failure_count,
            attempt_count,
            workload.minimization.wilson_confidence_level,
        )

    @classmethod
    def _meets_failure_policy(
        cls,
        report: ReplayReport,
        workload: WorkloadSpec,
    ) -> bool:
        """Check frequency and optional confidence-bound requirements."""

        failure_count, attempt_count, failure_rate = (
            cls._failure_statistics(report)
        )

        policy = workload.minimization

        if failure_count < policy.minimum_failure_count:
            return False

        if failure_rate < policy.minimum_failure_rate:
            return False

        if policy.minimum_wilson_lower_bound is not None:
            interval = wilson_score_interval(
                failure_count,
                attempt_count,
                policy.wilson_confidence_level,
            )

            if (
                interval.lower_bound
                < policy.minimum_wilson_lower_bound
            ):
                return False

        return True

    def minimize(self, workload: WorkloadSpec) -> MinimizationReport:
        original_requests = list(workload.requests)
        original_ids = [request.id for request in original_requests]

        oracle = workload.failure_oracle
        protected_ids: set[str] = set()

        if isinstance(
            oracle,
            (
                ResponseSignatureOracle,
                ResponseExpectationOracle,
                JsonSchemaExpectationOracle,
                CompletionIntegrityOracle,
            ),
        ):
            protected_ids.add(oracle.request_id)

        initial_report = self._replay_engine.replay(workload)

        (
            original_failure_count,
            original_attempt_count,
            original_failure_rate,
        ) = self._failure_statistics(initial_report)

        original_wilson_interval = self._wilson_interval(
            initial_report,
            workload,
        )

        policy = workload.minimization

        if not self._meets_failure_policy(initial_report, workload):
            return MinimizationReport(
                workload_id=workload.workload_id,
                status="not_reproduced",
                original_replay_report=initial_report,
                original_outcome=initial_report.outcome,
                final_outcome=initial_report.outcome,
                minimum_failure_count=policy.minimum_failure_count,
                minimum_failure_rate=policy.minimum_failure_rate,
                wilson_confidence_level=policy.wilson_confidence_level,
                minimum_wilson_lower_bound=(
                    policy.minimum_wilson_lower_bound
                ),
                original_wilson_interval=original_wilson_interval,
                final_wilson_interval=original_wilson_interval,
                original_failure_count=original_failure_count,
                original_attempt_count=original_attempt_count,
                original_failure_rate=original_failure_rate,
                final_failure_count=original_failure_count,
                final_attempt_count=original_attempt_count,
                final_failure_rate=original_failure_rate,
                original_request_ids=original_ids,
                minimized_request_ids=original_ids,
                original_request_count=len(original_requests),
                minimized_request_count=len(original_requests),
                replay_count=1,
                is_1_minimal=False,
                reason=(
                    "The original workload did not satisfy the configured "
                    "failure-preservation policy. No minimisation was attempted. "
                    f"Observed {original_failure_count}/{original_attempt_count} "
                    f"failures (rate {original_failure_rate:.3f}); required at "
                    f"least {policy.minimum_failure_count} failures and a "
                    f"failure rate of {policy.minimum_failure_rate:.3f}."
                ),
                steps=[],
                minimized_workload=workload,
            )

        current = original_requests
        current_report = initial_report
        steps: list[MinimizationStep] = []
        replay_count = 1
        candidate_index = 0

        def evaluate_candidate(
            candidate_requests: Sequence[RequestSpec],
            strategy: Literal["remove_chunk", "keep_chunk"],
            removed_ids: list[str],
        ) -> bool:
            nonlocal replay_count, candidate_index, current_report

            candidate_workload = self._build_candidate(
                workload,
                candidate_requests,
            )

            candidate_report = self._replay_engine.replay(candidate_workload)
            replay_count += 1
            candidate_index += 1

            failure_count, attempt_count, failure_rate = (
                self._failure_statistics(candidate_report)
            )
            wilson_interval = self._wilson_interval(
                candidate_report,
                workload,
            )

            accepted = self._meets_failure_policy(
                candidate_report,
                workload,
            )

            if accepted:
                current_report = candidate_report

            steps.append(
                MinimizationStep(
                    candidate_index=candidate_index,
                    strategy=strategy,
                    removed_request_ids=removed_ids,
                    candidate_request_ids=[
                        request.id for request in candidate_requests
                    ],
                    outcome=candidate_report.outcome,
                    failure_count=failure_count,
                    attempt_count=attempt_count,
                    failure_rate=failure_rate,
                    wilson_interval=wilson_interval,
                    accepted=accepted,
                )
            )

            return accepted

        granularity = min(2, len(current))
        is_1_minimal = len(current) <= 1

        while len(current) > 1:
            granularity = min(granularity, len(current))
            chunks = self._partition(current, granularity)
            reduced = False

            # Test complements, without deleting any protected request.
            for chunk in chunks:
                chunk_ids = {request.id for request in chunk}

                if protected_ids.intersection(chunk_ids):
                    continue

                candidate = [
                    request
                    for request in current
                    if request.id not in chunk_ids
                ]

                if not candidate:
                    continue

                removed_ids = [
                    request.id
                    for request in current
                    if request.id in chunk_ids
                ]

                if evaluate_candidate(candidate, "remove_chunk", removed_ids):
                    current = candidate
                    granularity = max(granularity - 1, 2)
                    reduced = True
                    break

            if reduced:
                continue

            # Test chunks, but every protected request must remain present.
            for chunk in chunks:
                kept_ids = {request.id for request in chunk}

                if not protected_ids.issubset(kept_ids):
                    continue

                if len(chunk) == len(current):
                    continue

                removed_ids = [
                    request.id
                    for request in current
                    if request.id not in kept_ids
                ]

                if evaluate_candidate(chunk, "keep_chunk", removed_ids):
                    current = list(chunk)
                    granularity = max(granularity - 1, 2)
                    reduced = True
                    break

            if reduced:
                continue

            if granularity >= len(current):
                is_1_minimal = True
                break

            granularity = min(len(current), granularity * 2)

        minimized_workload = self._build_candidate(workload, current)
        minimized_ids = [request.id for request in current]

        # A one-request workload cannot be reduced further by deleting
        # a non-empty request while keeping the workload valid.
        is_1_minimal = is_1_minimal or len(current) <= 1

        (
            final_failure_count,
            final_attempt_count,
            final_failure_rate,
        ) = self._failure_statistics(current_report)
        final_wilson_interval = self._wilson_interval(
            current_report,
            workload,
        )

        return MinimizationReport(
            workload_id=workload.workload_id,
            status="completed",
            original_replay_report=initial_report,
            original_outcome=initial_report.outcome,
            final_outcome=current_report.outcome,
            minimum_failure_count=policy.minimum_failure_count,
            minimum_failure_rate=policy.minimum_failure_rate,
            wilson_confidence_level=policy.wilson_confidence_level,
            minimum_wilson_lower_bound=(
                policy.minimum_wilson_lower_bound
            ),
            original_wilson_interval=original_wilson_interval,
            final_wilson_interval=final_wilson_interval,
            original_failure_count=original_failure_count,
            original_attempt_count=original_attempt_count,
            original_failure_rate=original_failure_rate,
            final_failure_count=final_failure_count,
            final_attempt_count=final_attempt_count,
            final_failure_rate=final_failure_rate,
            original_request_ids=original_ids,
            minimized_request_ids=minimized_ids,
            original_request_count=len(original_requests),
            minimized_request_count=len(current),
            replay_count=replay_count,
            is_1_minimal=is_1_minimal,
            reason=(
                "The failure was preserved according to the configured "
                "failure-preservation policy. No single removable request "
                "could be removed while preserving that policy."
                if is_1_minimal
                else (
                    "Minimisation completed while preserving the configured "
                    "failure-preservation policy."
                )
            ),
            steps=steps,
            minimized_workload=minimized_workload,
        )

    @staticmethod
    def _build_candidate(
        original: WorkloadSpec,
        requests: Sequence[RequestSpec],
    ) -> WorkloadSpec:
        payload = original.model_dump(mode="python")
        payload["requests"] = [
            request.model_dump(mode="python") for request in requests
        ]
        return WorkloadSpec.model_validate(payload)

    @staticmethod
    def _partition(
        requests: list[RequestSpec],
        count: int,
    ) -> list[list[RequestSpec]]:
        """Split requests into count contiguous, order-preserving chunks."""

        base_size, remainder = divmod(len(requests), count)
        chunks: list[list[RequestSpec]] = []
        start = 0

        for index in range(count):
            size = base_size + (1 if index < remainder else 0)
            chunks.append(requests[start: start + size])
            start += size

        return chunks
