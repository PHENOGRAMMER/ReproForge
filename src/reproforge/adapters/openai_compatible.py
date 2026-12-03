"""Adapter for OpenAI-compatible chat completion APIs."""

from __future__ import annotations

import os
from typing import Any

import httpx
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, ValidationError

from reproforge.core.models import RequestSpec


class OpenAICompatibleAdapterError(RuntimeError):
    """HTTP, configuration or response error from the inference adapter."""


class OpenAICompatibleConfig(BaseModel):
    """Configuration for an OpenAI-compatible inference endpoint."""

    model_config = ConfigDict(extra="forbid")

    base_url: AnyHttpUrl = Field(default="http://localhost:8000/v1", validate_default=True)
    model: str = Field(min_length=1)
    api_key_env: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )
    timeout_seconds: float = Field(default=30.0, gt=0)
    runtime_metadata: dict[str, Any] = Field(default_factory=dict)


class OpenAICompatibleAdapter:
    """Execute chat completions against an OpenAI-compatible HTTP endpoint."""

    _RESERVED_PARAMETERS = {"model", "messages", "stream", "seed"}

    def __init__(
        self,
        config: dict[str, Any],
        transport: httpx.BaseTransport | None = None,
        seed: int | None = None,
    ) -> None:
        try:
            self.config = OpenAICompatibleConfig.model_validate(config)
        except ValidationError as exc:
            raise OpenAICompatibleAdapterError(
                f"Invalid OpenAI-compatible adapter configuration: {exc}"
            ) from exc

        self._seed = seed
        self._endpoint = (
            f"{str(self.config.base_url).rstrip('/')}/chat/completions"
        )
        self._client = httpx.Client(
            timeout=self.config.timeout_seconds,
            transport=transport,
            headers={"Accept": "application/json"},
        )
        self._closed = False

    def execute(self, request: RequestSpec) -> dict[str, Any]:
        """Send one chat completion request and normalize its response."""

        if self._closed:
            raise OpenAICompatibleAdapterError(
                "The inference adapter has already been closed."
            )

        messages = self._build_messages(request)
        parameters = dict(request.parameters)

        reserved = self._RESERVED_PARAMETERS.intersection(parameters)
        if reserved:
            raise OpenAICompatibleAdapterError(
                "Request parameters cannot override reserved fields: "
                + ", ".join(sorted(reserved))
            )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            **parameters,
        }

        if self._seed is not None:
            payload["seed"] = self._seed

        headers: dict[str, str] = {}

        if self.config.api_key_env is not None:
            api_key = os.getenv(self.config.api_key_env)

            if not api_key:
                raise OpenAICompatibleAdapterError(
                    "The configured API key environment variable is missing "
                    f"or empty: {self.config.api_key_env}"
                )

            headers["Authorization"] = f"Bearer {api_key}"

        try:
            response = self._client.post(
                self._endpoint,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise OpenAICompatibleAdapterError(
                f"Inference endpoint returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OpenAICompatibleAdapterError(
                "Inference request timed out."
            ) from exc
        except httpx.RequestError as exc:
            raise OpenAICompatibleAdapterError(
                f"Inference endpoint request failed: {type(exc).__name__}."
            ) from exc

        try:
            result = response.json()
        except ValueError as exc:
            raise OpenAICompatibleAdapterError(
                "Inference endpoint returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise OpenAICompatibleAdapterError(
                "Inference response must be a JSON object."
            )

        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise OpenAICompatibleAdapterError(
                "Inference response did not contain any choices."
            )

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise OpenAICompatibleAdapterError(
                "The first inference choice is invalid."
            )

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise OpenAICompatibleAdapterError(
                "The first inference choice has no valid message."
            )

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise OpenAICompatibleAdapterError(
                "The inference message content must be a string or null."
            )

        usage = result.get("usage")

        return {
            "request_id": request.id,
            "response_id": result.get("id"),
            "model": result.get("model"),
            "content": content,
            "finish_reason": first_choice.get("finish_reason"),
            "usage": usage if isinstance(usage, dict) else None,
        }

    @staticmethod
    def _build_messages(request: RequestSpec) -> list[dict[str, Any]]:
        """Convert the workload input into chat messages."""

        supplied_messages = request.input.get("messages")

        if supplied_messages is not None:
            if not isinstance(supplied_messages, list) or not supplied_messages:
                raise OpenAICompatibleAdapterError(
                    "The messages input must be a non-empty list."
                )

            messages: list[dict[str, Any]] = []

            for item in supplied_messages:
                if not isinstance(item, dict):
                    raise OpenAICompatibleAdapterError(
                        "Every message must be a JSON object."
                    )

                role = item.get("role")
                if role not in {
                    "system",
                    "user",
                    "assistant",
                    "tool",
                    "developer",
                }:
                    raise OpenAICompatibleAdapterError(
                        f"Unsupported chat message role: {role!r}"
                    )

                if "content" not in item:
                    raise OpenAICompatibleAdapterError(
                        "Every chat message must contain a content field."
                    )

                messages.append(dict(item))

            return messages

        prompt = request.input.get("prompt")
        if not isinstance(prompt, str):
            raise OpenAICompatibleAdapterError(
                "Workload input must contain either a prompt string "
                "or a messages list."
            )

        return [{"role": "user", "content": prompt}]

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""

        if not self._closed:
            self._client.close()
            self._closed = True
