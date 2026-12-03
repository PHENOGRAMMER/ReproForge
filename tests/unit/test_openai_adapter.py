import json

import httpx
import pytest

from reproforge.adapters.openai_compatible import (
    OpenAICompatibleAdapter,
    OpenAICompatibleAdapterError,
)
from reproforge.core.models import RequestSpec


def make_request(
    prompt="Hello",
    parameters=None,
    messages=None,
):
    request_input = (
        {"messages": messages}
        if messages is not None
        else {"prompt": prompt}
    )

    return RequestSpec(
        id="request-001",
        input=request_input,
        parameters=parameters or {},
    )


def make_success_response():
    return {
        "id": "chatcmpl-test-001",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello from the test server.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 7,
            "total_tokens": 12,
        },
    }


def test_adapter_sends_openai_compatible_chat_request():
    observed = {}

    def handler(request):
        observed["url"] = str(request.url)
        observed["payload"] = json.loads(request.content)

        return httpx.Response(200, json=make_success_response())

    adapter = OpenAICompatibleAdapter(
        {
            "base_url": "http://localhost:8000/v1",
            "model": "test-model",
        },
        transport=httpx.MockTransport(handler),
    )

    try:
        result = adapter.execute(
            make_request(parameters={"temperature": 0.2, "max_tokens": 50})
        )
    finally:
        adapter.close()

    assert observed["url"] == (
        "http://localhost:8000/v1/chat/completions"
    )
    assert observed["payload"] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.2,
        "max_tokens": 50,
    }

    assert result["request_id"] == "request-001"
    assert result["response_id"] == "chatcmpl-test-001"
    assert result["content"] == "Hello from the test server."
    assert result["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] == 12


def test_adapter_supports_explicit_messages():
    observed = {}

    def handler(request):
        observed["payload"] = json.loads(request.content)
        return httpx.Response(200, json=make_success_response())

    adapter = OpenAICompatibleAdapter(
        {"model": "test-model"},
        transport=httpx.MockTransport(handler),
    )

    try:
        adapter.execute(
            make_request(
                messages=[
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Explain replay."},
                ]
            )
        )
    finally:
        adapter.close()

    assert observed["payload"]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Explain replay."},
    ]


def test_adapter_reads_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("REPROFORGE_TEST_API_KEY", "test-secret")
    observed = {}

    def handler(request):
        observed["authorization"] = request.headers.get("Authorization")
        return httpx.Response(200, json=make_success_response())

    adapter = OpenAICompatibleAdapter(
        {
            "model": "test-model",
            "api_key_env": "REPROFORGE_TEST_API_KEY",
        },
        transport=httpx.MockTransport(handler),
    )

    try:
        adapter.execute(make_request())
    finally:
        adapter.close()

    assert observed["authorization"] == "Bearer test-secret"


def test_missing_api_key_environment_variable_is_rejected(monkeypatch):
    monkeypatch.delenv("REPROFORGE_MISSING_KEY", raising=False)

    adapter = OpenAICompatibleAdapter(
        {
            "model": "test-model",
            "api_key_env": "REPROFORGE_MISSING_KEY",
        },
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=make_success_response())
        ),
    )

    try:
        with pytest.raises(
            OpenAICompatibleAdapterError,
            match="environment variable is missing",
        ):
            adapter.execute(make_request())
    finally:
        adapter.close()


def test_http_error_becomes_adapter_error():
    adapter = OpenAICompatibleAdapter(
        {"model": "test-model"},
        transport=httpx.MockTransport(
            lambda request: httpx.Response(500, json={"error": "internal"})
        ),
    )

    try:
        with pytest.raises(
            OpenAICompatibleAdapterError,
            match="HTTP 500",
        ):
            adapter.execute(make_request())
    finally:
        adapter.close()


def test_invalid_response_schema_becomes_adapter_error():
    adapter = OpenAICompatibleAdapter(
        {"model": "test-model"},
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"choices": []})
        ),
    )

    try:
        with pytest.raises(
            OpenAICompatibleAdapterError,
            match="did not contain any choices",
        ):
            adapter.execute(make_request())
    finally:
        adapter.close()


def test_reserved_parameters_cannot_override_protocol_fields():
    adapter = OpenAICompatibleAdapter(
        {"model": "test-model"},
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=make_success_response())
        ),
    )

    try:
        with pytest.raises(
            OpenAICompatibleAdapterError,
            match="reserved fields",
        ):
            adapter.execute(
                make_request(parameters={"model": "different-model"})
            )
    finally:
        adapter.close()


def test_adapter_rejects_non_string_prompt():
    adapter = OpenAICompatibleAdapter(
        {"model": "test-model"},
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=make_success_response())
        ),
    )

    try:
        with pytest.raises(
            OpenAICompatibleAdapterError,
            match="prompt string",
        ):
            adapter.execute(
                RequestSpec(
                    id="request-invalid",
                    input={"prompt": 123},
                    parameters={},
                )
            )
    finally:
        adapter.close()


def test_adapter_rejects_requests_after_close():
    adapter = OpenAICompatibleAdapter({"model": "test-model"})
    adapter.close()

    with pytest.raises(
        OpenAICompatibleAdapterError,
        match="already been closed",
    ):
        adapter.execute(make_request())

def test_adapter_forwards_execution_seed():
    observed = {}

    def handler(request):
        observed["payload"] = json.loads(request.content)
        return httpx.Response(200, json=make_success_response())

    adapter = OpenAICompatibleAdapter(
        {"model": "test-model"},
        transport=httpx.MockTransport(handler),
        seed=42,
    )

    try:
        adapter.execute(make_request())
    finally:
        adapter.close()

    assert observed["payload"]["seed"] == 42
