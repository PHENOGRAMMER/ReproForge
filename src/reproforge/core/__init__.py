"""Core workload models, oracle and replay engine."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from reproforge.core.loader import WorkloadFileError, load_workload
    from reproforge.core.models import (
        ExceptionSignatureOracle,
        ExecutionSpec,
        MinimizationSpec,
        RequestSpec,
        TargetSpec,
        WorkloadSpec,
    )
    from reproforge.core.oracle import (
        OracleEvaluation,
        ReplayOutcome,
        evaluate_exception_oracle,
    )
    from reproforge.core.replay import ReplayAttempt, ReplayEngine, ReplayReport

__all__ = [
    "ExceptionSignatureOracle",
    "ExecutionSpec",
    "MinimizationSpec",
    "OracleEvaluation",
    "ReplayAttempt",
    "ReplayEngine",
    "ReplayOutcome",
    "ReplayReport",
    "RequestSpec",
    "TargetSpec",
    "WorkloadFileError",
    "WorkloadSpec",
    "evaluate_exception_oracle",
    "load_workload",
]


def __getattr__(name: str) -> Any:
    import importlib

    module_map = {
        "WorkloadFileError": "reproforge.core.loader",
        "load_workload": "reproforge.core.loader",
        "ExceptionSignatureOracle": "reproforge.core.models",
        "ExecutionSpec": "reproforge.core.models",
        "MinimizationSpec": "reproforge.core.models",
        "RequestSpec": "reproforge.core.models",
        "TargetSpec": "reproforge.core.models",
        "WorkloadSpec": "reproforge.core.models",
        "OracleEvaluation": "reproforge.core.oracle",
        "ReplayOutcome": "reproforge.core.oracle",
        "evaluate_exception_oracle": "reproforge.core.oracle",
        "ReplayAttempt": "reproforge.core.replay",
        "ReplayEngine": "reproforge.core.replay",
        "ReplayReport": "reproforge.core.replay",
    }
    if name in module_map:
        mod = importlib.import_module(module_map[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
