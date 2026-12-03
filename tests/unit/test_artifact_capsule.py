import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from reproforge.artifacts.capsule import create_capsule
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.replay import ReplayEngine
from reproforge.minimizers import RequestMinimizer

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
            "minimized_workload.json",
            "minimization_report.json",
            "final_replay_report.json",
            "manifest.json",
        }

        assert set(archive.namelist()) == expected_files

        manifest = json.loads(archive.read("manifest.json"))

        assert manifest["format"] == "reproforge-failure-capsule"
        assert manifest["schema_version"] == "1.0"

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
