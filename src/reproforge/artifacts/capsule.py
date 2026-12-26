from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from math import isclose
from pathlib import Path
from typing import Literal
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from reproforge.core.adaptive_replay import (
    AdaptiveReplayPolicy,
    AdaptiveReplayReport,
    allocate_candidate_alpha,
)
from reproforge.core.diagnostics import (
    DiagnosisReport,
    diagnose_failure,
)
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayReport
from reproforge.core.statistics import (
    beta_binomial_mixture_confidence_sequence,
)
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveMinimizationReport,
)
from reproforge.minimizers.request_minimizer import MinimizationReport

_SCHEMA_1_0_CONTENT_FILES = {
    "original_workload.json",
    "minimized_workload.json",
    "minimization_report.json",
    "final_replay_report.json",
}

_SCHEMA_1_1_CONTENT_FILES = {
    *_SCHEMA_1_0_CONTENT_FILES,
    "original_replay_report.json",
    "original_diagnosis.json",
    "minimized_diagnosis.json",
}

_MAX_ENTRY_SIZE = 50 * 1024 * 1024
_MAX_TOTAL_SIZE = 100 * 1024 * 1024


class CapsuleVerificationReport(BaseModel):
    valid: bool
    workload_id: str | None = None
    verified_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class _DiagnosisEvidenceEnvelope(BaseModel):
    """Bind a diagnosis to the exact replay evidence it analyzes."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    replay_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    diagnosis: DiagnosisReport


def _json_bytes(data: object) -> bytes:
    return (
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _diagnosis_evidence_bytes(
    replay_bytes: bytes,
    diagnosis: DiagnosisReport,
) -> bytes:
    """Serialize a diagnosis with a hash of its exact replay evidence."""

    envelope = _DiagnosisEvidenceEnvelope(
        replay_report_sha256=sha256(replay_bytes).hexdigest(),
        diagnosis=diagnosis,
    )

    return _json_bytes(envelope.model_dump(mode="json"))


def _validate_diagnosis_evidence(
    envelope_bytes: bytes,
    replay_bytes: bytes,
    workload: WorkloadSpec,
    replay: ReplayReport,
) -> None:
    """Validate the diagnosis, its workload and its exact replay reference."""

    envelope = _DiagnosisEvidenceEnvelope.model_validate_json(
        envelope_bytes
    )

    actual_replay_hash = sha256(replay_bytes).hexdigest()

    if envelope.replay_report_sha256 != actual_replay_hash:
        raise ValueError(
            "Diagnosis replay hash does not match its archived replay report."
        )

    if envelope.diagnosis.workload_id != workload.workload_id:
        raise ValueError(
            "Diagnosis belongs to a different workload."
        )

    expected_diagnosis = diagnose_failure(workload, replay)

    if (
        envelope.diagnosis.model_dump(mode="json")
        != expected_diagnosis.model_dump(mode="json")
    ):
        raise ValueError(
            "Archived diagnosis does not match the referenced replay evidence."
        )


def _tool_version() -> str:
    try:
        return version("reproforge")
    except PackageNotFoundError:
        return "unknown"


def _validate_adaptive_replay_evidence(
    report: AdaptiveReplayReport,
    expected_workload_id: str,
    expected_candidate_index: int,
    expected_policy: AdaptiveReplayPolicy,
) -> None:
    """Validate adaptive replay statistics and confidence evidence."""

    if report.workload_id != expected_workload_id:
        raise ValueError(
            "Adaptive replay belongs to another workload."
        )

    if report.candidate_index != expected_candidate_index:
        raise ValueError(
            "Adaptive replay candidate index is inconsistent."
        )

    if report.policy != expected_policy:
        raise ValueError(
            "Adaptive replay policy does not match minimization policy."
        )

    expected_alpha = allocate_candidate_alpha(
        expected_policy.confidence_level,
        expected_candidate_index,
    )

    if not isclose(
        report.candidate_alpha,
        expected_alpha,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Adaptive candidate alpha allocation is inconsistent."
        )

    expected_candidate_confidence = 1.0 - expected_alpha

    if not isclose(
        report.candidate_confidence_level,
        expected_candidate_confidence,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Adaptive candidate confidence level is inconsistent."
        )

    if (
        report.experiment_confidence_level
        != expected_policy.confidence_level
    ):
        raise ValueError(
            "Adaptive experiment confidence level is inconsistent."
        )

    attempts = report.attempts

    if report.replay_count != len(attempts):
        raise ValueError(
            "Adaptive replay count does not match its attempts."
        )

    expected_attempt_numbers = list(range(1, len(attempts) + 1))

    if [attempt.attempt for attempt in attempts] != expected_attempt_numbers:
        raise ValueError(
            "Adaptive replay attempt numbering is inconsistent."
        )

    failure_count = sum(
        attempt.outcome is ReplayOutcome.FAIL
        for attempt in attempts
    )

    inconclusive_count = sum(
        attempt.outcome is ReplayOutcome.INCONCLUSIVE
        for attempt in attempts
    )

    observation_count = len(attempts) - inconclusive_count

    if report.failure_count != failure_count:
        raise ValueError(
            "Adaptive failure count does not match its attempts."
        )

    if report.inconclusive_count != inconclusive_count:
        raise ValueError(
            "Adaptive inconclusive count does not match its attempts."
        )

    if report.observation_count != observation_count:
        raise ValueError(
            "Adaptive observation count does not match its attempts."
        )

    expected_rate = (
        failure_count / observation_count
        if observation_count > 0
        else None
    )

    if expected_rate is None:
        if report.observed_failure_rate is not None:
            raise ValueError(
                "Adaptive failure rate should be null without observations."
            )
    elif (
        report.observed_failure_rate is None
        or not isclose(
            report.observed_failure_rate,
            expected_rate,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    ):
        raise ValueError(
            "Adaptive observed failure rate is inconsistent."
        )

    sequence = report.confidence_sequence

    if (
        sequence.failure_count != failure_count
        or sequence.observation_count != observation_count
        or sequence.confidence_level
        != report.candidate_confidence_level
        or sequence.prior_alpha != expected_policy.prior_alpha
        or sequence.prior_beta != expected_policy.prior_beta
    ):
        raise ValueError(
            "Adaptive confidence-sequence parameters are inconsistent."
        )

    expected_sequence = beta_binomial_mixture_confidence_sequence(
        failure_count=failure_count,
        attempt_count=observation_count,
        confidence_level=report.candidate_confidence_level,
        prior_alpha=expected_policy.prior_alpha,
        prior_beta=expected_policy.prior_beta,
    )

    if not (
        isclose(
            sequence.lower_bound,
            expected_sequence.lower_bound,
            rel_tol=1e-9,
            abs_tol=1e-10,
        )
        and isclose(
            sequence.upper_bound,
            expected_sequence.upper_bound,
            rel_tol=1e-9,
            abs_tol=1e-10,
        )
    ):
        raise ValueError(
            "Adaptive confidence-sequence bounds failed recalculation."
        )

    if report.decision == "accepted":
        if (
            observation_count < expected_policy.minimum_attempts
            or failure_count < expected_policy.minimum_failure_count
            or sequence.lower_bound < expected_policy.target_failure_rate
        ):
            raise ValueError(
                "Adaptive accepted decision does not satisfy its policy."
            )

    elif report.decision == "rejected":
        if (
            observation_count < expected_policy.minimum_attempts
            or sequence.upper_bound >= expected_policy.target_failure_rate
        ):
            raise ValueError(
                "Adaptive rejected decision is inconsistent with its evidence."
            )

    elif report.decision == "inconclusive":
        if (
            inconclusive_count == 0
            or not attempts
            or attempts[-1].outcome is not ReplayOutcome.INCONCLUSIVE
        ):
            raise ValueError(
                "Adaptive inconclusive decision has no matching attempt."
            )

    elif report.decision == "unresolved":
        if (
            report.replay_count != expected_policy.maximum_attempts
            or inconclusive_count > 0
            or observation_count < expected_policy.minimum_attempts
        ):
            raise ValueError(
                "Adaptive unresolved decision is inconsistent with its budget."
            )


def _validate_adaptive_minimization_evidence(
    report: AdaptiveMinimizationReport,
) -> None:
    """Validate all candidate-level adaptive minimization evidence."""

    if report.status != "completed":
        raise ValueError(
            "Adaptive minimization is not complete."
        )

    policy = report.policy

    _validate_adaptive_replay_evidence(
        report.original_adaptive_report,
        report.workload_id,
        1,
        policy,
    )

    if report.original_adaptive_report.decision != "accepted":
        raise ValueError(
            "The original workload was not adaptively accepted."
        )

    expected_candidate_count = len(report.steps) + 1

    if report.candidate_evaluation_count != expected_candidate_count:
        raise ValueError(
            "Adaptive candidate evaluation count is inconsistent."
        )

    if (
        report.next_candidate_index
        != report.candidate_evaluation_count + 1
    ):
        raise ValueError(
            "The next adaptive candidate index is inconsistent."
        )

    expected_indexes = list(
        range(2, report.next_candidate_index)
    )

    actual_indexes = [
        step.candidate_index
        for step in report.steps
    ]

    if actual_indexes != expected_indexes:
        raise ValueError(
            "Adaptive candidate indexes are missing, duplicated or unordered."
        )

    expected_replay_count = (
        report.original_adaptive_report.replay_count
        + sum(
            step.adaptive_report.replay_count
            for step in report.steps
        )
    )

    if report.replay_count != expected_replay_count:
        raise ValueError(
            "Adaptive total replay count is inconsistent."
        )

    last_accepted_report = report.original_adaptive_report

    for step in report.steps:
        if step.adaptive_report.candidate_index != step.candidate_index:
            raise ValueError(
                "Adaptive step candidate index does not match its report."
            )

        _validate_adaptive_replay_evidence(
            step.adaptive_report,
            report.workload_id,
            step.candidate_index,
            policy,
        )

        expected_accepted = (
            step.adaptive_report.decision == "accepted"
        )

        if step.accepted != expected_accepted:
            raise ValueError(
                "Adaptive step acceptance does not match its decision."
            )

        if step.accepted:
            last_accepted_report = step.adaptive_report

    if report.final_adaptive_report != last_accepted_report:
        raise ValueError(
            "The final adaptive report does not match the last "
            "accepted candidate."
        )

    if report.final_adaptive_report.decision != "accepted":
        raise ValueError(
            "The final minimized candidate was not adaptively accepted."
        )

    if report.final_outcome is not ReplayOutcome.FAIL:
        raise ValueError(
            "The final adaptive minimization outcome is inconsistent."
        )


def create_capsule(
    output_path: Path,
    original_workload: WorkloadSpec,
    minimization_report: MinimizationReport | AdaptiveMinimizationReport,
    final_replay_report: ReplayReport,
) -> Path:
    """Create a portable capsule after verifying failure reproduction."""

    if minimization_report.status != "completed":
        raise ValueError(
            "Cannot create a capsule from an incomplete minimisation."
        )

    if final_replay_report.outcome is not ReplayOutcome.FAIL:
        raise ValueError(
            "The minimized workload must reproduce the declared failure "
            "before a capsule can be created."
        )

    adaptive_attempts: list[dict[str, object]] | None = None
    if isinstance(
        minimization_report,
        AdaptiveMinimizationReport,
    ):
        adaptive_verification = minimization_report.final_verification
        if adaptive_verification is None:
            raise ValueError(
                "Adaptive capsule creation requires independent "
                "final verification evidence."
            )

        if adaptive_verification.policy != minimization_report.policy:
            raise ValueError(
                "Adaptive final verification used a different policy."
            )

        _validate_adaptive_minimization_evidence(
            minimization_report
        )

        _validate_adaptive_replay_evidence(
            adaptive_verification,
            minimization_report.workload_id,
            minimization_report.next_candidate_index,
            minimization_report.policy,
        )

        if adaptive_verification.decision != "accepted":
            raise ValueError(
                "Adaptive final verification must be accepted "
                "before a capsule can be created."
            )
        if (
            adaptive_verification.candidate_index
            != minimization_report.next_candidate_index
        ):
            raise ValueError(
                "Adaptive final verification used an unexpected "
                "candidate index."
            )
        if adaptive_verification.workload_id != minimization_report.workload_id:
            raise ValueError(
                "Adaptive final verification belongs to another workload."
            )
        adaptive_attempts = [
            attempt.model_dump(mode="json")
            for attempt in adaptive_verification.attempts
        ]
        if adaptive_attempts != [
            attempt.model_dump(mode="json")
            for attempt in final_replay_report.attempts
        ]:
            raise ValueError(
                "Adaptive verification attempts do not match "
                "the final replay evidence."
            )

    if final_replay_report.workload_id != minimization_report.workload_id:
        raise ValueError("The final replay belongs to a different workload.")

    if original_workload.workload_id != minimization_report.workload_id:
        raise ValueError(
            "The original workload does not match the minimisation.")

    if (
        [
            request.id
            for request in minimization_report.minimized_workload.requests
        ]
        != minimization_report.minimized_request_ids
    ):
        raise ValueError(
            "The minimisation report does not match its workload.")

    if isinstance(
        minimization_report,
        AdaptiveMinimizationReport,
    ):
        original_replay_report = (
            minimization_report.original_adaptive_report.to_replay_report()
        )
    else:
        original_replay_report = (
            minimization_report.original_replay_report
        )

    if original_replay_report.workload_id != original_workload.workload_id:
        raise ValueError(
            "The original replay belongs to a different workload."
        )

    original_diagnosis = diagnose_failure(
        original_workload,
        original_replay_report,
    )

    minimized_diagnosis = diagnose_failure(
        minimization_report.minimized_workload,
        final_replay_report,
    )

    original_replay_bytes = _json_bytes(
        original_replay_report.model_dump(mode="json")
    )

    final_replay_bytes = _json_bytes(
        final_replay_report.model_dump(mode="json")
    )

    files = {
        "original_workload.json": _json_bytes(
            original_workload.model_dump(mode="json")
        ),
        "original_replay_report.json": original_replay_bytes,
        "original_diagnosis.json": _diagnosis_evidence_bytes(
            original_replay_bytes,
            original_diagnosis,
        ),
        "minimized_workload.json": _json_bytes(
            minimization_report.minimized_workload.model_dump(mode="json")
        ),
        "minimization_report.json": _json_bytes(
            minimization_report.model_dump(
                mode="json",
                exclude={"minimized_workload"},
            )
        ),
        "final_replay_report.json": final_replay_bytes,
        "minimized_diagnosis.json": _diagnosis_evidence_bytes(
            final_replay_bytes,
            minimized_diagnosis,
        ),
    }

    manifest = {
        "format": "reproforge-failure-capsule",
        "schema_version": "1.1",
        "workload_id": original_workload.workload_id,
        "tool_version": _tool_version(),
        "created_at": datetime.now(UTC).isoformat(),
        "files": {
            name: {
                "sha256": sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
            for name, content in files.items()
        },
    }

    files["manifest.json"] = _json_bytes(manifest)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")

    try:
        with ZipFile(
            temporary_path,
            mode="w",
            compression=ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for name, content in files.items():
                archive.writestr(name, content)

        temporary_path.replace(output_path)

        verification = verify_capsule(output_path)
        if not verification.valid:
            output_path.unlink(missing_ok=True)
            raise ValueError(
                "The generated capsule failed verification: "
                + "; ".join(verification.errors)
            )

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return output_path


def verify_capsule(capsule_path: Path) -> CapsuleVerificationReport:
    """Verify capsule structure, checksums, schemas and replay evidence."""

    try:
        with ZipFile(capsule_path, mode="r") as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]

            if len(names) != len(set(names)):
                raise ValueError("The capsule contains duplicate filenames.")

            total_size = 0

            for entry in entries:
                if entry.flag_bits & 0x1:
                    raise ValueError(
                        "Encrypted capsule entries are not supported.")

                if entry.file_size > _MAX_ENTRY_SIZE:
                    raise ValueError(
                        f"Capsule entry exceeds size limit: {entry.filename}"
                    )

                total_size += entry.file_size

            if total_size > _MAX_TOTAL_SIZE:
                raise ValueError(
                    "The capsule exceeds the total uncompressed size limit.")

            manifest = json.loads(archive.read("manifest.json"))

            if not isinstance(manifest, dict):
                raise ValueError("The capsule manifest must be a JSON object.")

            if manifest.get("format") != "reproforge-failure-capsule":
                raise ValueError("Unrecognized capsule format.")

            schema_version = manifest.get("schema_version")

            if schema_version == "1.0":
                content_files = _SCHEMA_1_0_CONTENT_FILES
            elif schema_version == "1.1":
                content_files = _SCHEMA_1_1_CONTENT_FILES
            else:
                raise ValueError("Unsupported capsule schema version.")

            expected_names = content_files | {"manifest.json"}

            if set(names) != expected_names:
                missing = expected_names - set(names)
                unexpected = set(names) - expected_names
                raise ValueError(
                    f"Unexpected capsule contents. Missing: {sorted(missing)}; "
                    f"unexpected: {sorted(unexpected)}"
                )

            manifest_files = manifest.get("files")

            if not isinstance(manifest_files, dict):
                raise ValueError("The manifest files field is invalid.")

            if set(manifest_files) != content_files:
                raise ValueError(
                    "The manifest does not describe the expected files.")

            contents: dict[str, bytes] = {}

            for name in sorted(content_files):
                metadata = manifest_files[name]

                if not isinstance(metadata, dict):
                    raise ValueError(f"Invalid manifest metadata for {name}.")

                expected_hash = metadata.get("sha256")
                expected_size = metadata.get("size_bytes")

                if (
                    not isinstance(expected_hash, str)
                    or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
                ):
                    raise ValueError(f"Invalid SHA-256 value for {name}.")

                if (
                    not isinstance(expected_size, int)
                    or isinstance(expected_size, bool)
                    or expected_size < 0
                ):
                    raise ValueError(
                        f"Invalid file size in manifest for {name}.")

                content = archive.read(name)

                if len(content) != expected_size:
                    raise ValueError(f"File size mismatch for {name}.")

                actual_hash = sha256(content).hexdigest()

                if actual_hash != expected_hash:
                    raise ValueError(f"SHA-256 mismatch for {name}.")

                contents[name] = content

        original = WorkloadSpec.model_validate_json(
            contents["original_workload.json"]
        )
        minimized = WorkloadSpec.model_validate_json(
            contents["minimized_workload.json"]
        )
        minimization = json.loads(contents["minimization_report.json"])

        if not isinstance(minimization, dict):
            raise ValueError(
                "The minimization report must be a JSON object."
            )

        replay = ReplayReport.model_validate_json(
            contents["final_replay_report.json"]
        )

        workload_id = manifest.get("workload_id")

        if not isinstance(workload_id, str) or not workload_id:
            raise ValueError("The manifest workload ID is invalid.")

        if not (
            original.workload_id
            == minimized.workload_id
            == replay.workload_id
            == workload_id
        ):
            raise ValueError(
                "Workload IDs are inconsistent across capsule files.")

        if schema_version == "1.1":
            original_replay = ReplayReport.model_validate_json(
                contents["original_replay_report.json"]
            )

            if original_replay.workload_id != workload_id:
                raise ValueError(
                    "The original replay belongs to another workload."
                )

            _validate_diagnosis_evidence(
                contents["original_diagnosis.json"],
                contents["original_replay_report.json"],
                original,
                original_replay,
            )

            _validate_diagnosis_evidence(
                contents["minimized_diagnosis.json"],
                contents["final_replay_report.json"],
                minimized,
                replay,
            )

        if minimization.get("status") != "completed":
            raise ValueError("The minimisation report is not complete.")

        if minimization.get("workload_id") != workload_id:
            raise ValueError(
                "The minimisation report belongs to another workload.")

        minimized_ids = [request.id for request in minimized.requests]

        if minimization.get("minimized_request_ids") != minimized_ids:
            raise ValueError(
                "The minimized workload does not match its report.")

        if "original_adaptive_report" in minimization:
            adaptive_minimization = (
                AdaptiveMinimizationReport.model_validate(
                    {
                        **minimization,
                        "minimized_workload": minimized.model_dump(
                            mode="python"
                        ),
                    }
                )
            )

            if schema_version == "1.1":
                projected_original_replay = (
                    adaptive_minimization.original_adaptive_report
                    .to_replay_report()
                )

                if (
                    projected_original_replay.model_dump(mode="json")
                    != original_replay.model_dump(mode="json")
                ):
                    raise ValueError(
                        "Original replay does not match the adaptive "
                        "replay evidence."
                    )

            _validate_adaptive_minimization_evidence(
                adaptive_minimization
            )

            adaptive_verification = (
                adaptive_minimization.final_verification
            )
            if adaptive_verification is None:
                raise ValueError(
                    "Adaptive capsule is missing independent final verification."
                )
            _validate_adaptive_replay_evidence(
                adaptive_verification,
                workload_id,
                adaptive_minimization.next_candidate_index,
                adaptive_minimization.policy,
            )
            if adaptive_verification.decision != "accepted":
                raise ValueError(
                    "Adaptive final verification was not accepted."
                )
            serialized_adaptive_attempts = [
                attempt.model_dump(mode="json")
                for attempt in adaptive_verification.attempts
            ]
            serialized_replay_attempts = [
                attempt.model_dump(mode="json")
                for attempt in replay.attempts
            ]
            if serialized_adaptive_attempts != serialized_replay_attempts:
                raise ValueError(
                    "Adaptive verification attempts do not match "
                    "the final replay evidence."
                )
            expected_replay_outcome = (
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
            if replay.outcome is not expected_replay_outcome:
                raise ValueError(
                    "Final replay outcome is inconsistent with its attempts."
                )
        elif schema_version == "1.1":
            standard_minimization = MinimizationReport.model_validate(
                {
                    **minimization,
                    "minimized_workload": minimized.model_dump(
                        mode="python"
                    ),
                }
            )

            if (
                standard_minimization.original_replay_report.model_dump(
                    mode="json"
                )
                != original_replay.model_dump(mode="json")
            ):
                raise ValueError(
                    "Original replay does not match the minimization report."
                )

            if (
                standard_minimization.original_outcome
                is not standard_minimization.original_replay_report.outcome
            ):
                raise ValueError(
                    "Original outcome does not match the original replay report."
                )

        original_ids = [request.id for request in original.requests]

        if minimization.get("original_request_ids") != original_ids:
            raise ValueError(
                "The original workload does not match its report.")

        if minimization.get("final_outcome") != ReplayOutcome.FAIL.value:
            raise ValueError(
                "The minimisation report does not record a reproduced failure.")

        if replay.outcome is not ReplayOutcome.FAIL:
            raise ValueError(
                "The final replay evidence does not show the expected failure.")

        return CapsuleVerificationReport(
            valid=True,
            workload_id=workload_id,
            verified_files=sorted(expected_names),
        )

    except (
        OSError,
        BadZipFile,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        ValidationError,
    ) as exc:
        return CapsuleVerificationReport(
            valid=False,
            errors=[str(exc)],
        )
