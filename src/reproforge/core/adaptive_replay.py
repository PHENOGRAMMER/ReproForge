
"""Adaptive replay using time-uniform confidence sequences."""

from math import isfinite
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayAttempt, ReplayEngine, ReplayReport
from reproforge.core.statistics import (
    BetaBinomialMixtureConfidenceSequence,
    beta_binomial_mixture_confidence_sequence,
)

AdaptiveDecision = Literal[
    "accepted",
    "rejected",
    "inconclusive",
    "unresolved",
]


class SingleAttemptReplayRunner(Protocol):
    """Interface for executing one numbered workload replay."""

    def replay_attempt(
        self,
        workload: WorkloadSpec,
        attempt_number: int,
    ) -> ReplayAttempt: ...


class AdaptiveReplayPolicy(BaseModel):
    """Controls an adaptive candidate replay experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_failure_rate: float = Field(gt=0.0, lt=1.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)

    minimum_attempts: int = Field(default=5, ge=1)
    maximum_attempts: int = Field(default=50, ge=1)
    minimum_failure_count: int = Field(default=1, ge=1)

    prior_alpha: float = Field(default=0.5, gt=0.0)
    prior_beta: float = Field(default=0.5, gt=0.0)

    @model_validator(mode="after")
    def validate_attempt_budget(self) -> "AdaptiveReplayPolicy":
        if self.maximum_attempts < self.minimum_attempts:
            raise ValueError(
                "maximum_attempts cannot be less than minimum_attempts."
            )

        if self.minimum_failure_count > self.maximum_attempts:
            raise ValueError(
                "minimum_failure_count cannot exceed maximum_attempts."
            )

        return self


class AdaptiveReplayReport(BaseModel):
    """Evidence and statistical decision from adaptive replay."""

    model_config = ConfigDict(extra="forbid")

    workload_id: str
    candidate_index: int

    experiment_confidence_level: float
    candidate_alpha: float
    candidate_confidence_level: float

    policy: AdaptiveReplayPolicy

    attempts: list[ReplayAttempt]
    replay_count: int = Field(ge=1)
    observation_count: int = Field(ge=0)
    inconclusive_count: int = Field(ge=0)

    failure_count: int = Field(ge=0)
    observed_failure_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    confidence_sequence: BetaBinomialMixtureConfidenceSequence

    decision: AdaptiveDecision
    reason: str

    def to_replay_report(self) -> ReplayReport:
        """Project adaptive attempt evidence into a standard replay report.

        The adaptive statistical decision is deliberately not used as
        the aggregate replay outcome.
        """

        if not self.attempts:
            raise ValueError(
                "Adaptive replay report must contain at least one attempt."
            )

        if self.replay_count != len(self.attempts):
            raise ValueError(
                "Adaptive replay count is inconsistent with its attempts."
            )

        if any(
            attempt.outcome is ReplayOutcome.FAIL
            for attempt in self.attempts
        ):
            outcome = ReplayOutcome.FAIL
        elif any(
            attempt.outcome is ReplayOutcome.INCONCLUSIVE
            for attempt in self.attempts
        ):
            outcome = ReplayOutcome.INCONCLUSIVE
        else:
            outcome = ReplayOutcome.PASS

        return ReplayReport(
            workload_id=self.workload_id,
            outcome=outcome,
            attempts=self.attempts,
        )


def allocate_candidate_alpha(
    experiment_confidence_level: float,
    candidate_index: int,
) -> float:
    """Allocate experiment-wide error probability to one candidate.

    Uses alpha_i = alpha / (i * (i + 1)).

    The allocations sum to the experiment-wide alpha over infinitely
    many candidate indexes.
    """

    if (
        isinstance(experiment_confidence_level, bool)
        or not isinstance(experiment_confidence_level, (int, float))
        or not isfinite(experiment_confidence_level)
        or not 0.0 < experiment_confidence_level < 1.0
    ):
        raise ValueError(
            "experiment_confidence_level must be between 0 and 1."
        )

    if (
        isinstance(candidate_index, bool)
        or not isinstance(candidate_index, int)
        or candidate_index < 1
    ):
        raise ValueError(
            "candidate_index must be a positive integer."
        )

    experiment_alpha = 1.0 - experiment_confidence_level

    return experiment_alpha / (
        candidate_index * (candidate_index + 1)
    )


class AdaptiveReplayEngine:
    """Run a candidate until statistical evidence supports a decision."""

    def __init__(
        self,
        replay_engine: SingleAttemptReplayRunner | None = None,
    ) -> None:
        self._replay_engine = replay_engine or ReplayEngine()

    def replay(
        self,
        workload: WorkloadSpec,
        candidate_index: int,
        policy: AdaptiveReplayPolicy,
    ) -> AdaptiveReplayReport:
        """Execute numbered attempts until a decision or budget limit."""

        candidate_alpha = allocate_candidate_alpha(
            policy.confidence_level,
            candidate_index,
        )

        candidate_confidence_level = 1.0 - candidate_alpha

        attempts: list[ReplayAttempt] = []
        failure_count = 0
        observation_count = 0
        inconclusive_count = 0

        confidence_sequence = (
            beta_binomial_mixture_confidence_sequence(
                failure_count=0,
                attempt_count=0,
                confidence_level=candidate_confidence_level,
                prior_alpha=policy.prior_alpha,
                prior_beta=policy.prior_beta,
            )
        )

        decision: AdaptiveDecision | None = None
        reason = ""

        for attempt_number in range(
            1,
            policy.maximum_attempts + 1,
        ):
            attempt = self._replay_engine.replay_attempt(
                workload,
                attempt_number,
            )

            if attempt.attempt != attempt_number:
                raise RuntimeError(
                    "Replay runner returned an unexpected attempt number: "
                    f"expected {attempt_number}, received {attempt.attempt}."
                )

            attempts.append(attempt)

            if attempt.outcome is ReplayOutcome.INCONCLUSIVE:
                inconclusive_count += 1
                decision = "inconclusive"
                reason = (
                    f"Attempt {attempt_number} was inconclusive. "
                    "The attempt was not counted as a Bernoulli observation. "
                    "Adaptive replay stopped."
                )
                break

            observation_count += 1

            if attempt.outcome is ReplayOutcome.FAIL:
                failure_count += 1

            confidence_sequence = (
                beta_binomial_mixture_confidence_sequence(
                    failure_count=failure_count,
                    attempt_count=observation_count,
                    confidence_level=candidate_confidence_level,
                    prior_alpha=policy.prior_alpha,
                    prior_beta=policy.prior_beta,
                )
            )

            if observation_count < policy.minimum_attempts:
                continue

            if (
                failure_count >= policy.minimum_failure_count
                and confidence_sequence.lower_bound
                >= policy.target_failure_rate
            ):
                decision = "accepted"
                reason = (
                    "The confidence sequence lower bound reached "
                    "the target failure rate."
                )
                break

            if (
                confidence_sequence.upper_bound
                < policy.target_failure_rate
            ):
                decision = "rejected"
                reason = (
                    "The confidence sequence upper bound fell below "
                    "the target failure rate."
                )
                break

        if decision is None:
            decision = "unresolved"
            reason = (
                "The maximum replay budget was reached without "
                "sufficient statistical evidence to accept or reject "
                "the candidate."
            )

        observed_failure_rate = (
            failure_count / observation_count
            if observation_count > 0
            else None
        )

        return AdaptiveReplayReport(
            workload_id=workload.workload_id,
            candidate_index=candidate_index,
            experiment_confidence_level=policy.confidence_level,
            candidate_alpha=candidate_alpha,
            candidate_confidence_level=candidate_confidence_level,
            policy=policy,
            attempts=attempts,
            replay_count=len(attempts),
            observation_count=observation_count,
            inconclusive_count=inconclusive_count,
            failure_count=failure_count,
            observed_failure_rate=observed_failure_rate,
            confidence_sequence=confidence_sequence,
            decision=decision,
            reason=reason,
        )
