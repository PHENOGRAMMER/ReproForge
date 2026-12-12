"""Deterministic, stateful adapter for testing ReproForge."""

from typing import Any

from reproforge.core.models import RequestSpec


class SyntheticInferenceError(RuntimeError):
    """The intentionally triggered target failure."""


class SyntheticAdapterError(RuntimeError):
    """An invalid synthetic request or adapter operation."""


class SyntheticAdapter:
    """Stateful inference substitute with deterministic failure controls."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        attempt_number: int = 1,
    ) -> None:
        self._armed = False
        self._stage = 0
        self._stabilized = False
        self._attempt_number = attempt_number

        schedule = (config or {}).get("intermittent_failure_schedule")

        if schedule is not None:
            if not isinstance(schedule, list) or not all(
                type(value) is bool for value in schedule
            ):
                raise SyntheticAdapterError(
                    "intermittent_failure_schedule must be a list of booleans"
                )

            if attempt_number < 1 or attempt_number > len(schedule):
                raise SyntheticAdapterError(
                    "intermittent_failure_schedule does not contain "
                    f"attempt {attempt_number}"
                )

        self._intermittent_failure_schedule = schedule

        response_overrides = (config or {}).get("response_overrides", {})
        if not isinstance(response_overrides, dict) or any(
            not isinstance(request_id, str)
            or not request_id
            or not isinstance(content, str)
            for request_id, content in response_overrides.items()
        ):
            raise SyntheticAdapterError(
                "response_overrides must map non-empty request IDs "
                "to string content"
            )
        self._response_overrides = response_overrides

        finish_reason_overrides = (config or {}).get(
            "finish_reason_overrides",
            {},
        )
        if not isinstance(finish_reason_overrides, dict) or any(
            not isinstance(request_id, str)
            or not request_id
            or not isinstance(reason, str)
            or not reason.strip()
            for request_id, reason in finish_reason_overrides.items()
        ):
            raise SyntheticAdapterError(
                "finish_reason_overrides must map non-empty request IDs "
                "to non-empty finish reasons"
            )
        self._finish_reason_overrides = finish_reason_overrides

    def execute(self, request: RequestSpec) -> dict[str, Any]:
        """Execute a synthetic state transition or inference request."""

        action = request.input.get("action")

        if action == "initialize":
            if self._stage == 0:
                self._stage = 1
                status = "initialized"
            else:
                status = "ignored"

            return {"request_id": request.id, "status": status}

        if action == "load":
            if self._stage == 1:
                self._stage = 2
                status = "loaded"
            else:
                status = "ignored"

            return {"request_id": request.id, "status": status}

        if action == "configure":
            if self._stage == 2:
                self._stage = 3
                status = "configured"
            else:
                status = "ignored"

            return {"request_id": request.id, "status": status}

        if action == "stabilize":
            self._stabilized = True
            return {
                "request_id": request.id,
                "status": "stabilized",
            }

        # Preserve the original two-stage failure mechanism.
        if action == "arm":
            self._armed = True
            return {
                "request_id": request.id,
                "status": "armed",
            }

        if action != "infer":
            raise SyntheticAdapterError(
                f"Unsupported synthetic action: {action!r}"
            )

        prompt: Any = request.input.get("prompt")

        if not isinstance(prompt, str):
            raise SyntheticAdapterError(
                "Synthetic inference requires a string prompt"
            )

        if prompt == "unrelated-error":
            raise RuntimeError("unrelated synthetic runtime error")

        if prompt == "trigger" and (self._armed or self._stage == 3):
            should_fail = True

            if (
                self._intermittent_failure_schedule is not None
                and not self._stabilized
            ):
                should_fail = self._intermittent_failure_schedule[
                    self._attempt_number - 1
                ]

            if should_fail:
                raise SyntheticInferenceError(
                    "armed synthetic failure triggered"
                )

        content = self._response_overrides.get(
            request.id,
            f"synthetic response: {prompt}",
        )
        response = {
            "request_id": request.id,
            "output": content,
            "content": content,
        }
        if request.id in self._finish_reason_overrides:
            response["finish_reason"] = (
                self._finish_reason_overrides[request.id]
            )
        return response

    def close(self) -> None:
        """Synthetic adapter has no external resources to release."""
