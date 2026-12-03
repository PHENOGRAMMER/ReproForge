"""JSON workload loading and validation."""

import json
from pathlib import Path
from typing import Any

from reproforge.core.models import WorkloadSpec


class WorkloadFileError(ValueError):
    """Raised when a workload file cannot be read or parsed as JSON."""


def load_workload(path: str | Path) -> WorkloadSpec:
    """Load a JSON workload and validate it against the v1 specification.

    UTF-8 BOMs are accepted to support files created by common Windows tools.
    Pydantic validation errors are deliberately allowed to propagate so callers
    can inspect their structured validation details.
    """

    workload_path = Path(path)

    try:
        raw_text = workload_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise WorkloadFileError(
            f"Could not read workload file '{workload_path}': {exc}"
        ) from exc

    try:
        payload: Any = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise WorkloadFileError(
            f"Invalid JSON in '{workload_path.name}' at "
            f"line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    return WorkloadSpec.model_validate(payload)