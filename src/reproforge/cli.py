from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from reproforge.artifacts.capsule import create_capsule, verify_capsule
from reproforge.core.adaptive_replay import (
    AdaptiveReplayEngine,
    AdaptiveReplayPolicy,
)
from reproforge.core.analytics import analyze_experiment
from reproforge.core.comparison import (
    compare_analysis_reports,
    load_analysis_report,
)
from reproforge.core.diagnostics import diagnose_failure
from reproforge.core.loader import WorkloadFileError, load_workload
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine, ReplayReport
from reproforge.minimizers import RequestMinimizer
from reproforge.minimizers.adaptive_request_minimizer import (
    AdaptiveRequestMinimizer,
)


def _exit_code(outcome: ReplayOutcome) -> int:
    if outcome is ReplayOutcome.FAIL:
        return 1

    if outcome is ReplayOutcome.INCONCLUSIVE:
        return 2

    return 0


def run_replay(
    workload_path: Path,
    output_path: Path | None = None,
) -> int:
    try:
        workload = load_workload(workload_path)
    except (WorkloadFileError, ValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    report = ReplayEngine().replay(workload)
    serialized = json.dumps(report.model_dump(mode="json"), indent=2)

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(serialized + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write replay report: {exc}", file=sys.stderr)
            return 2

    print(serialized)
    return _exit_code(report.outcome)

def load_replay_report(path: Path) -> ReplayReport:
    """Load and validate a saved replay report without executing a workload."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read replay report: {exc}") from exc

    try:
        return ReplayReport.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid replay report: {exc}") from exc


def run_diagnose(
    workload_path: Path,
    output_path: Path | None = None,
    replay_report_path: Path | None = None,
) -> int:
    try:
        workload = load_workload(workload_path)

        if replay_report_path is None:
            replay = ReplayEngine().replay(workload)
        else:
            replay = load_replay_report(replay_report_path)

        diagnosis = diagnose_failure(workload, replay)

    except (WorkloadFileError, ValidationError, ValueError) as exc:
        print(f"Diagnosis error: {exc}", file=sys.stderr)
        return 2

    serialized = json.dumps(diagnosis.model_dump(mode="json"), indent=2)

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(serialized + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write diagnosis report: {exc}", file=sys.stderr)
            return 2

    print(serialized)
    return 0


def run_analyze(
    workload_path: Path,
    output_path: Path | None = None,
    warmup_count: int = 1,
) -> int:
    try:
        workload = load_workload(workload_path)
    except (WorkloadFileError, ValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if warmup_count < 0:
        print("Error: warmup_count cannot be negative.", file=sys.stderr)
        return 2

    if warmup_count > workload.execution.repeat_count:
        print(
            "Error: warmup_count cannot exceed the workload repeat_count.",
            file=sys.stderr,
        )
        return 2

    replay = ReplayEngine().replay(workload)
    analytics = analyze_experiment(
        workload,
        replay,
        warmup_count=warmup_count,
    )

    result = {
        "replay_report": replay.model_dump(mode="json"),
        "analytics": analytics.model_dump(mode="json"),
    }
    serialized = json.dumps(result, indent=2)

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(serialized + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write analytics report: {exc}", file=sys.stderr)
            return 2

    print(serialized)
    return _exit_code(replay.outcome)


def run_reanalyze(
    workload_path: Path,
    report_path: Path,
    output_path: Path | None = None,
    warmup_count: int = 1,
) -> int:
    """Recalculate analytics from saved replay evidence without inference."""

    try:
        workload = load_workload(workload_path)
        previous_report = load_analysis_report(report_path)

        saved_analytics = previous_report["analytics"]
        saved_replay = previous_report["replay_report"]

        replay = ReplayReport.model_validate(saved_replay)

        if replay.workload_id != workload.workload_id:
            raise ValueError(
                "The replay report workload ID does not match the workload."
            )

        if saved_analytics.get("workload_id") != workload.workload_id:
            raise ValueError(
                "The saved analytics workload ID does not match the workload."
            )

        if len(replay.attempts) != workload.execution.repeat_count:
            raise ValueError(
                "The saved replay attempt count does not match the "
                "workload repeat_count."
            )

        if saved_analytics.get("attempt_count") != len(replay.attempts):
            raise ValueError(
                "The saved analytics attempt count does not match "
                "the replay evidence."
            )

        expected_outcome = (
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

        if replay.outcome is not expected_outcome:
            raise ValueError(
                "The saved replay outcome is inconsistent with its attempts."
            )

        expected_configuration = analyze_experiment(
            workload,
            replay,
            warmup_count=0,
        ).configuration.model_dump(mode="json")

        saved_configuration = saved_analytics["configuration"]

        identity_fields = (
            "adapter",
            "model",
            "base_url",
            "seed",
            "repeat_count",
            "request_count",
            "analyzed_request_id",
            "request_parameters",
            "input_sha256",
        )

        mismatched_fields = [
            field
            for field in identity_fields
            if saved_configuration.get(field) != expected_configuration.get(field)
        ]

        # Older reports predate runtime_metadata. Validate it when present.
        if (
            "runtime_metadata" in saved_configuration
            and saved_configuration["runtime_metadata"]
            != expected_configuration["runtime_metadata"]
        ):
            mismatched_fields.append("runtime_metadata")

        if mismatched_fields:
            raise ValueError(
                "The supplied workload does not match the saved experiment "
                f"configuration. Mismatched fields: {', '.join(mismatched_fields)}"
            )

        analytics = analyze_experiment(
            workload,
            replay,
            warmup_count=warmup_count,
        )

    except (WorkloadFileError, ValidationError, ValueError) as exc:
        print(f"Reanalysis error: {exc}", file=sys.stderr)
        return 2

    result = {
        "replay_report": replay.model_dump(mode="json"),
        "analytics": analytics.model_dump(mode="json"),
    }
    serialized = json.dumps(result, indent=2)

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                serialized + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            print(
                f"Could not write reanalysis report: {exc}",
                file=sys.stderr,
            )
            return 2

    print(serialized)
    return _exit_code(replay.outcome)


def run_compare(
    report_a_path: Path,
    report_b_path: Path,
    output_path: Path | None = None,
) -> int:
    """Compare two saved analytics reports without rerunning inference."""

    try:
        report_a = load_analysis_report(report_a_path)
        report_b = load_analysis_report(report_b_path)
        comparison = compare_analysis_reports(report_a, report_b)
    except ValueError as exc:
        print(f"Comparison error: {exc}", file=sys.stderr)
        return 2

    serialized = json.dumps(comparison, indent=2)

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(serialized + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write comparison report: {exc}", file=sys.stderr)
            return 2

    print(serialized)
    return 0


def run_adaptive_minimize(
    workload_path: Path,
    output_path: Path | None = None,
    capsule_path: Path | None = None,
    target_failure_rate: float = 0.5,
    confidence_level: float = 0.95,
    minimum_attempts: int = 5,
    maximum_attempts: int = 50,
    minimum_failure_count: int = 1,
    prior_alpha: float = 0.5,
    prior_beta: float = 0.5,
) -> int:
    """Run adaptive minimization with independent final verification."""

    try:
        workload = load_workload(workload_path)
    except (WorkloadFileError, ValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        policy = AdaptiveReplayPolicy(
            target_failure_rate=target_failure_rate,
            confidence_level=confidence_level,
            minimum_attempts=minimum_attempts,
            maximum_attempts=maximum_attempts,
            minimum_failure_count=minimum_failure_count,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
        )

        minimizer = AdaptiveRequestMinimizer()
        report = minimizer.minimize(workload, policy)

    except (ValueError, ValidationError) as exc:
        print(
            f"Adaptive minimization error: {exc}",
            file=sys.stderr,
        )
        return 2

    if report.status != "completed":
        result = report.model_dump(
            mode="json",
            exclude={"minimized_workload"},
        )
        print(json.dumps(result, indent=2))
        return 2

    # The next unused candidate index is reserved for independent
    # final verification and gets its own alpha allocation.
    try:
        verification = AdaptiveReplayEngine().replay(
            report.minimized_workload,
            candidate_index=report.next_candidate_index,
            policy=report.policy,
        )
    except (ValueError, ValidationError) as exc:
        print(
            f"Adaptive verification error: {exc}",
            file=sys.stderr,
        )
        return 2

    report.final_verification = verification

    if verification.decision != "accepted":
        result = report.model_dump(
            mode="json",
            exclude={"minimized_workload"},
        )

        result["verification_error"] = (
            "Independent adaptive verification was not accepted. "
            f"Decision: {verification.decision}. "
            f"{verification.reason} No verified artifact was exported."
        )

        print(json.dumps(result, indent=2))
        return 2

    # An accepted decision requires at least one observed failure
    # and no inconclusive attempt.
    final_replay = ReplayReport(
        workload_id=workload.workload_id,
        outcome=ReplayOutcome.FAIL,
        attempts=verification.attempts,
    )

    try:
        if output_path is not None:
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path.write_text(
                json.dumps(
                    report.minimized_workload.model_dump(
                        mode="json"
                    ),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        if capsule_path is not None:
            create_capsule(
                output_path=capsule_path,
                original_workload=workload,
                minimization_report=report,
                final_replay_report=final_replay,
            )

    except (OSError, ValueError) as exc:
        print(
            f"Adaptive artifact export error: {exc}",
            file=sys.stderr,
        )
        return 2

    result = report.model_dump(
        mode="json",
        exclude={"minimized_workload"},
    )

    result["final_verification_replay_report"] = (
        final_replay.model_dump(mode="json")
    )

    result["output_path"] = (
        str(output_path) if output_path else None
    )

    result["capsule_path"] = (
        str(capsule_path) if capsule_path else None
    )

    print(json.dumps(result, indent=2))
    return 0


def run_minimize(
    workload_path: Path,
    output_path: Path | None = None,
    capsule_path: Path | None = None,
) -> int:
    try:
        workload = load_workload(workload_path)
    except (WorkloadFileError, ValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    report = RequestMinimizer().minimize(workload)

    if report.status != "completed":
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 2

    final_replay = ReplayEngine().replay(report.minimized_workload)

    if final_replay.outcome is not ReplayOutcome.FAIL:
        result = report.model_dump(
            mode="json",
            exclude={"minimized_workload"},
        )
        result["final_verification"] = final_replay.model_dump(mode="json")
        result["verification_error"] = (
            "The independently replayed minimized workload did not reproduce "
            "the declared failure. No verified artifact was exported."
        )
        print(json.dumps(result, indent=2))
        return 2

    try:
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    report.minimized_workload.model_dump(mode="json"),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        if capsule_path is not None:
            create_capsule(
                output_path=capsule_path,
                original_workload=workload,
                minimization_report=report,
                final_replay_report=final_replay,
            )

    except (OSError, ValueError) as exc:
        print(f"Artifact export error: {exc}", file=sys.stderr)
        return 2

    result = report.model_dump(
        mode="json",
        exclude={"minimized_workload"},
    )
    result["final_verification"] = final_replay.model_dump(mode="json")
    result["output_path"] = str(output_path) if output_path else None
    result["capsule_path"] = str(capsule_path) if capsule_path else None

    print(json.dumps(result, indent=2))
    return 0


def run_verify_capsule(capsule_path: Path) -> int:
    report = verify_capsule(capsule_path)
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.valid else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reproforge",
        description="Automated failure reproduction and minimisation.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    replay_parser = subparsers.add_parser(
        "replay",
        help="Replay a workload and evaluate its failure oracle.",
    )
    replay_parser.add_argument("workload_path", type=Path)

    replay_parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the replay JSON report.",
    )

    diagnose_parser = subparsers.add_parser(
        "diagnose",
        help="Diagnose a workload using a new replay or saved replay evidence.",
    )
    diagnose_parser.add_argument("workload_path", type=Path)
    diagnose_parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the diagnosis JSON report.",
    )
    diagnose_parser.add_argument(
        "--replay-report",
        type=Path,
        help="Use a saved replay report instead of executing the workload.",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run a workload and calculate experiment analytics.",
    )
    analyze_parser.add_argument("workload_path", type=Path)
    analyze_parser.add_argument(
        "--output",
        type=Path,
        help="Optional combined replay and analytics JSON report.",
    )
    analyze_parser.add_argument(
        "--warmup-count",
        type=int,
        default=1,
        help="Number of initial replay attempts excluded from measured statistics.",
    )
    reanalyze_parser = subparsers.add_parser(
        "reanalyze",
        help="Recalculate analytics from saved replay evidence without inference.",
    )
    reanalyze_parser.add_argument("workload_path", type=Path)
    reanalyze_parser.add_argument("report_path", type=Path)
    reanalyze_parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the updated replay and analytics report.",
    )
    reanalyze_parser.add_argument(
        "--warmup-count",
        type=int,
        default=1,
        help="Number of initial replay attempts excluded from measured statistics.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two saved experiment analytics reports.",
    )
    compare_parser.add_argument("report_a", type=Path)
    compare_parser.add_argument("report_b", type=Path)
    compare_parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the comparison JSON report.",
    )

    minimize_parser = subparsers.add_parser(
        "minimize",
        help="Minimize a failing workload while preserving its failure.",
    )
    minimize_parser.add_argument("workload_path", type=Path)
    minimize_parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the minimized workload JSON.",
    )
    minimize_parser.add_argument(
        "--capsule",
        type=Path,
        help="Optional path for a portable reproduction ZIP capsule.",
    )
    minimize_parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Use confidence-sequence-based adaptive minimization.",
    )
    minimize_parser.add_argument(
        "--target-failure-rate",
        type=float,
        default=0.5,
        help="Minimum target failure probability for adaptive acceptance.",
    )
    minimize_parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Experiment-wide confidence level for alpha allocation.",
    )
    minimize_parser.add_argument(
        "--minimum-attempts",
        type=int,
        default=5,
        help="Minimum adaptive replay attempts per candidate.",
    )
    minimize_parser.add_argument(
        "--maximum-attempts",
        type=int,
        default=50,
        help="Maximum adaptive replay attempts per candidate.",
    )
    minimize_parser.add_argument(
        "--minimum-failure-count",
        type=int,
        default=1,
        help="Minimum observed failures required for acceptance.",
    )
    minimize_parser.add_argument(
        "--prior-alpha",
        type=float,
        default=0.5,
        help="Beta-binomial prior alpha parameter.",
    )
    minimize_parser.add_argument(
        "--prior-beta",
        type=float,
        default=0.5,
        help="Beta-binomial prior beta parameter.",
    )

    verify_parser = subparsers.add_parser(
        "verify-capsule",
        help="Verify the structure, checksums and evidence in a ZIP capsule.",
    )
    verify_parser.add_argument("capsule_path", type=Path)

    args = parser.parse_args(argv)

    if args.command == "replay":
        return run_replay(args.workload_path, args.output)

    if args.command == "diagnose":
        return run_diagnose(
            args.workload_path,
            args.output,
            args.replay_report,
        )

    if args.command == "analyze":
        return run_analyze(
            args.workload_path,
            args.output,
            args.warmup_count,
        )

    if args.command == "reanalyze":
        return run_reanalyze(
            args.workload_path,
            args.report_path,
            args.output,
            args.warmup_count,
        )

    if args.command == "compare":
        return run_compare(
            args.report_a,
            args.report_b,
            args.output,
        )

    if args.command == "minimize":
        if args.adaptive:
            return run_adaptive_minimize(
                workload_path=args.workload_path,
                output_path=args.output,
                capsule_path=args.capsule,
                target_failure_rate=args.target_failure_rate,
                confidence_level=args.confidence_level,
                minimum_attempts=args.minimum_attempts,
                maximum_attempts=args.maximum_attempts,
                minimum_failure_count=args.minimum_failure_count,
                prior_alpha=args.prior_alpha,
                prior_beta=args.prior_beta,
            )

        return run_minimize(
            args.workload_path,
            args.output,
            args.capsule,
        )

    if args.command == "verify-capsule":
        return run_verify_capsule(args.capsule_path)

    parser.error("Unknown command.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
