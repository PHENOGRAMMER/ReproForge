"""Common adapter interface."""

from typing import Any, Protocol

from reproforge.core.models import RequestSpec


class InferenceAdapter(Protocol):
    """An adapter that executes requests within a replay session."""

    def execute(self, request: RequestSpec) -> dict[str, Any]:
        """Execute a request and return a JSON-compatible result."""
        ...

    def close(self) -> None:
        """Release adapter resources."""
        ...
