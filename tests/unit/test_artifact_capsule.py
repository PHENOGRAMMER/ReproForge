import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from reproforge.artifacts.capsule import (
    create_capsule,
    verify_capsule,
)
from reproforge.core.adaptive_replay import (
    AdaptiveReplayEngine,
    AdaptiveReplayPolicy,
)
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine, ReplayReport
from reproforge.minimizers import RequestMinimizer
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveRequestMinimizer,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_capsule_contains_evidence_and_valid_checksums(tmp_path):
    workload = load_workload(FIXTURE_PATH)
    minimization_report = RequestMinimizer().minimize(workload)
    final_replay = ReplayEngine().replay(
        minimization_report.minimized_workload
    )

    capsule_path = tmp_path / "failure-capsule.zip"

    result = create_capsule(
        capsule_path,
        workload,
        minimization_report,
        final_replay,
    )

    assert result.exists()

    with ZipFile(result) as archive:
        assert archive.testzip() is None

        expected_files = {
            "original_workload.json",
            "original_replay_report.json",
            "original_diagnosis.json",
            "minimized_workload.json",
            "minimization_report.json",
            "final_replay_report.json",
            "minimized_diagnosis.json",
            "manifest.json",
        }

        assert set(archive.namelist()) == expected_files

        manifest = json.loads(archive.read("manifest.json"))

        assert manifest["format"] == "reproforge-failure-capsule"
        assert manifest["schema_version"] == "1.1"

        for name, metadata in manifest["files"].items():
            content = archive.read(name)

            assert hashlib.sha256(content).hexdigest() == metadata["sha256"]
            assert len(content) == metadata["size_bytes"]

        minimized = json.loads(
            archive.read("minimized_workload.json")
        )

        assert [request["id"] for request in minimized["requests"]] == [
            "request-arm",
            "request-trigger",
        ]

        replay = json.loads(
            archive.read("final_replay_report.json")
        )

        assert replay["outcome"] == "FAIL"

        original_replay_bytes = archive.read("original_replay_report.json")
        final_replay_bytes = archive.read("final_replay_report.json")

        original_diagnosis = json.loads(
            archive.read("original_diagnosis.json")
        )
        minimized_diagnosis = json.loads(
            archive.read("minimized_diagnosis.json")
        )

        assert original_diagnosis["schema_version"] == "1.0"
        assert minimized_diagnosis["schema_version"] == "1.0"

        assert (
            original_diagnosis["replay_report_sha256"]
            == hashlib.sha256(original_replay_bytes).hexdigest()
        )

        assert (
            minimized_diagnosis["replay_report_sha256"]
            == hashlib.sha256(final_replay_bytes).hexdigest()
        )

        assert (
            original_diagnosis["diagnosis"]["workload_id"]
            == workload.workload_id
        )

        assert (
            minimized_diagnosis["diagnosis"]["workload_id"]
            == workload.workload_id
        )


def test_capsule_rejects_non_reproducing_final_workload(tmp_path):
    workload = load_workload(FIXTURE_PATH)
    minimization_report = RequestMinimizer().minimize(workload)

    control_request = next(
        request
        for request in workload.requests
        if request.id == "request-control"
    )

    candidate_payload = workload.model_dump(mode="python")
    candidate_payload["requests"] = [
        control_request.model_dump(mode="python")
    ]
    non_failing_workload = WorkloadSpec.model_validate(candidate_payload)

    non_failing_replay = ReplayEngine().replay(non_failing_workload)

    with pytest.raises(ValueError, match="must reproduce"):
        create_capsule(
            tmp_path / "invalid-capsule.zip",
            workload,
            minimization_report,
            non_failing_replay,
        )


def test_adaptive_capsule_requires_independent_verification(tmp_path):
    workload = load_workload(FIXTURE_PATH)
    minimization_report = AdaptiveRequestMinimizer().minimize(
        workload,
        AdaptiveReplayPolicy(
            target_failure_rate=0.05,
            minimum_attempts=3,
            maximum_attempts=100,
        ),
    )
    final_replay = ReplayEngine().replay(
        minimization_report.minimized_workload
    )

    with pytest.raises(
        ValueError,
        match="requires independent final verification",
    ):
        create_capsule(
            tmp_path / "unverified-adaptive-capsule.zip",
            workload,
            minimization_report,
            final_replay,
        )


def test_adaptive_capsule_contains_accepted_verification(tmp_path):
    workload = load_workload(FIXTURE_PATH)
    minimization_report = AdaptiveRequestMinimizer().minimize(
        workload,
        AdaptiveReplayPolicy(
            target_failure_rate=0.05,
            minimum_attempts=3,
            maximum_attempts=100,
        ),
    )
    verification = AdaptiveReplayEngine().replay(
        minimization_report.minimized_workload,
        candidate_index=minimization_report.next_candidate_index,
        policy=minimization_report.policy,
    )
    minimization_report.final_verification = verification
    final_replay = ReplayReport(
        workload_id=verification.workload_id,
        outcome=ReplayOutcome.FAIL,
        attempts=verification.attempts,
    )

    capsule_path = create_capsule(
        tmp_path / "adaptive-capsule.zip",
        workload,
        minimization_report,
        final_replay,
    )

    assert verify_capsule(capsule_path).valid is True
