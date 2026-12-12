
"""Request minimization using adaptive statistical replay."""

from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from reproforge.core.adaptive_replay import (
    AdaptiveReplayEngine,
    AdaptiveReplayPolicy,
    AdaptiveReplayReport,
)
from reproforge.core.models import (
    CompletionIntegrityOracle,
    JsonSchemaExpectationOracle,
    RequestSpec,
    ResponseExpectationOracle,
    ResponseSignatureOracle,
    WorkloadSpec,
)
from reproforge.core.oracle import ReplayOutcome


class AdaptiveReplayRunner(Protocol):
    """Interface for adaptive workload evaluation."""

    def replay(
        self,
        workload: WorkloadSpec,
        candidate_index: int,
        policy: AdaptiveReplayPolicy,
    ) -> AdaptiveReplayReport: ...


class AdaptiveMinimizationStep(BaseModel):
    """Evidence from one adaptive candidate evaluation."""

    candidate_index: int = Field(ge=1)
    strategy: Literal["remove_chunk", "keep_chunk"]
    removed_request_ids: list[str]
    candidate_request_ids: list[str]
    adaptive_report: AdaptiveReplayReport
    accepted: bool


class AdaptiveMinimizationReport(BaseModel):
    """Complete evidence from adaptive request minimization."""

    workload_id: str
    status: Literal["not_reproduced", "completed"]

    original_outcome: ReplayOutcome
    final_outcome: ReplayOutcome

    policy: AdaptiveReplayPolicy
    original_adaptive_report: AdaptiveReplayReport
    final_adaptive_report: AdaptiveReplayReport

    original_request_ids: list[str]
    minimized_request_ids: list[str]
    original_request_count: int
    minimized_request_count: int

    # Sum of individual replay attempts across all candidate evaluations.
    replay_count: int = Field(ge=1)

    candidate_evaluation_count: int = Field(ge=1)

    # Reserved for an independent final verification after minimization.
    next_candidate_index: int = Field(ge=1)

    is_1_minimal: bool
    reason: str

    steps: list[AdaptiveMinimizationStep]
    minimized_workload: WorkloadSpec
    final_verification: AdaptiveReplayReport | None = None


class AdaptiveRequestMinimizer:
    """Minimize ordered requests using confidence-sequence decisions."""

    def __init__(
        self,
        replay_engine: AdaptiveReplayRunner | None = None,
    ) -> None:
        self._replay_engine = (
            replay_engine or AdaptiveReplayEngine()
        )

    @staticmethod
    def _aggregate_outcome(
        report: AdaptiveReplayReport,
    ) -> ReplayOutcome:
        """Aggregate observed attempt outcomes for reporting."""

        if any(
            attempt.outcome is ReplayOutcome.FAIL
            for attempt in report.attempts
        ):
            return ReplayOutcome.FAIL

        if any(
            attempt.outcome is ReplayOutcome.INCONCLUSIVE
            for attempt in report.attempts
        ):
            return ReplayOutcome.INCONCLUSIVE

        return ReplayOutcome.PASS

    @staticmethod
    def _effective_policy(
        workload: WorkloadSpec,
        policy: AdaptiveReplayPolicy,
    ) -> AdaptiveReplayPolicy:
        """Ensure adaptive settings do not weaken workload requirements."""

        minimization = workload.minimization

        if not minimization.enabled:
            raise ValueError(
                "The workload has request minimization disabled."
            )

        if minimization.minimum_wilson_lower_bound is not None:
            raise ValueError(
                "Adaptive minimization uses a time-uniform confidence "
                "sequence. The fixed-sample minimum_wilson_lower_bound "
                "setting cannot be combined with adaptive mode. "
                "Configure target_failure_rate instead."
            )

        effective_failure_count = max(
            policy.minimum_failure_count,
            minimization.minimum_failure_count,
        )

        effective_target_rate = max(
            policy.target_failure_rate,
            minimization.minimum_failure_rate,
        )

        if effective_target_rate >= 1.0:
            raise ValueError(
                "Adaptive target failure rate must be less than 1.0."
            )

        return AdaptiveReplayPolicy.model_validate(
            {
                **policy.model_dump(),
                "minimum_failure_count": effective_failure_count,
                "target_failure_rate": effective_target_rate,
            }
        )

    def minimize(
        self,
        workload: WorkloadSpec,
        policy: AdaptiveReplayPolicy,
    ) -> AdaptiveMinimizationReport:
        """Minimize a workload using adaptive candidate decisions.

        Candidate index 1 is reserved for the original workload.
        Every subsequently evaluated candidate receives a unique index.
        """

        effective_policy = self._effective_policy(
            workload,
            policy,
        )

        original_requests = list(workload.requests)
        original_ids = [
            request.id for request in original_requests
        ]

        protected_ids: set[str] = set()
        oracle = workload.failure_oracle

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

        # Candidate 1: verify that the original workload meets the policy.
        original_report = self._replay_engine.replay(
            workload,
            candidate_index=1,
            policy=effective_policy,
        )

        original_outcome = self._aggregate_outcome(
            original_report
        )

        next_candidate_index = 2
        total_replay_count = original_report.replay_count

        if original_report.decision != "accepted":
            return AdaptiveMinimizationReport(
                workload_id=workload.workload_id,
                status="not_reproduced",
                original_outcome=original_outcome,
                final_outcome=original_outcome,
                policy=effective_policy,
                original_adaptive_report=original_report,
                final_adaptive_report=original_report,
                original_request_ids=original_ids,
                minimized_request_ids=original_ids,
                original_request_count=len(original_requests),
                minimized_request_count=len(original_requests),
                replay_count=total_replay_count,
                candidate_evaluation_count=1,
                next_candidate_index=next_candidate_index,
                is_1_minimal=False,
                reason=(
                    "The original workload did not receive an adaptive "
                    f"acceptance decision. Decision: "
                    f"{original_report.decision}. "
                    f"{original_report.reason}"
                ),
                steps=[],
                minimized_workload=workload,
            )

        current = original_requests
        current_report = original_report

        steps: list[AdaptiveMinimizationStep] = []
        candidate_count = 1

        is_1_minimal = len(current) <= 1

        granularity = min(2, len(current))

        while len(current) > 1:
            granularity = min(granularity, len(current))

            chunks = self._partition(current, granularity)
            reduced = False

            # Only unresolved single-request removals at the final
            # granularity invalidate a 1-minimality claim.
            final_level_unresolved = False

            def evaluate_candidate(
                candidate_requests: Sequence[RequestSpec],
                strategy: Literal["remove_chunk", "keep_chunk"],
                removed_ids: list[str],
            ) -> bool:
                nonlocal next_candidate_index
                nonlocal total_replay_count
                nonlocal candidate_count
                nonlocal current_report
                nonlocal final_level_unresolved

                candidate_workload = self._build_candidate(
                    workload,
                    candidate_requests,
                )

                assigned_index = next_candidate_index

                candidate_report = self._replay_engine.replay(
                    candidate_workload,
                    candidate_index=assigned_index,
                    policy=effective_policy,
                )

                next_candidate_index += 1
                candidate_count += 1
                total_replay_count += candidate_report.replay_count

                accepted = (
                    candidate_report.decision == "accepted"
                )

                if accepted:
                    current_report = candidate_report
                elif (
                    strategy == "remove_chunk"
                    and len(removed_ids) == 1
                    and candidate_report.decision
                    in {"inconclusive", "unresolved"}
                ):
                    final_level_unresolved = True

                steps.append(
                    AdaptiveMinimizationStep(
                        candidate_index=assigned_index,
                        strategy=strategy,
                        removed_request_ids=removed_ids,
                        candidate_request_ids=[
                            request.id
                            for request in candidate_requests
                        ],
                        adaptive_report=candidate_report,
                        accepted=accepted,
                    )
                )

                return accepted

            # Test complements while protecting response-oracle targets.
            for chunk in chunks:
                chunk_ids = {
                    request.id for request in chunk
                }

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

                if evaluate_candidate(
                    candidate,
                    "remove_chunk",
                    removed_ids,
                ):
                    current = candidate
                    granularity = max(
                        granularity - 1,
                        2,
                    )
                    reduced = True
                    break

            if reduced:
                continue

            # Test chunks, preserving all protected requests.
            for chunk in chunks:
                kept_ids = {
                    request.id for request in chunk
                }

                if not protected_ids.issubset(kept_ids):
                    continue

                if len(chunk) == len(current):
                    continue

                removed_ids = [
                    request.id
                    for request in current
                    if request.id not in kept_ids
                ]

                if evaluate_candidate(
                    chunk,
                    "keep_chunk",
                    removed_ids,
                ):
                    current = list(chunk)
                    granularity = max(granularity - 1, 2)
                    reduced = True
                    break

            if reduced:
                continue

            if granularity >= len(current):
                is_1_minimal = not final_level_unresolved
                break

            granularity = min(
                len(current),
                granularity * 2,
            )

        # A valid workload must contain at least one request.
        # Reaching one request therefore establishes 1-minimality.
        reached_minimum_valid_size = len(current) == 1

        if reached_minimum_valid_size:
            is_1_minimal = True

        minimized_workload = self._build_candidate(
            workload,
            current,
        )

        minimized_ids = [
            request.id for request in current
        ]

        final_outcome = self._aggregate_outcome(
            current_report
        )

        if reached_minimum_valid_size:
            reason = (
                "Adaptive minimization reached the minimum valid "
                "workload size of one request. Removing that request "
                "would produce an invalid empty workload."
            )
        elif is_1_minimal:
            reason = (
                "Adaptive minimization completed. Every tested "
                "single-request removal was statistically rejected "
                "under the configured confidence-sequence policy."
            )
        else:
            reason = (
                "Adaptive minimization completed, but 1-minimality "
                "was not established because at least one final "
                "single-request removal remained unresolved or inconclusive."
            )

        return AdaptiveMinimizationReport(
            workload_id=workload.workload_id,
            status="completed",
            original_outcome=original_outcome,
            final_outcome=final_outcome,
            policy=effective_policy,
            original_adaptive_report=original_report,
            final_adaptive_report=current_report,
            original_request_ids=original_ids,
            minimized_request_ids=minimized_ids,
            original_request_count=len(original_requests),
            minimized_request_count=len(current),
            replay_count=total_replay_count,
            candidate_evaluation_count=candidate_count,
            next_candidate_index=next_candidate_index,
            is_1_minimal=is_1_minimal,
            reason=reason,
            steps=steps,
            minimized_workload=minimized_workload,
        )

    @staticmethod
    def _build_candidate(
        original: WorkloadSpec,
        requests: Sequence[RequestSpec],
    ) -> WorkloadSpec:
        """Build a validated candidate without mutating the original."""

        payload = original.model_dump(mode="python")
        payload["requests"] = [
            request.model_dump(mode="python")
            for request in requests
        ]
        payload["execution"]["repeat_count"] = max(
            original.execution.repeat_count,
            original.minimization.minimum_failure_count,
        )

        return WorkloadSpec.model_validate(payload)

    @staticmethod
    def _partition(
        requests: list[RequestSpec],
        count: int,
    ) -> list[list[RequestSpec]]:
        """Split requests into contiguous, order-preserving chunks."""

        base_size, remainder = divmod(len(requests), count)
        chunks: list[list[RequestSpec]] = []
        start = 0

        for index in range(count):
            size = base_size + (1 if index < remainder else 0)

            chunks.append(requests[start: start + size])
            start += size

        return chunks
