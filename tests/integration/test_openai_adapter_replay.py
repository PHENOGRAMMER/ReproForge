from pathlib import Path

import httpx

import reproforge.core.replay as replay_module
from reproforge.adapters.openai_compatible import OpenAICompatibleAdapter
from reproforge.core.loader import load_workload
from reproforge.core.models import WorkloadSpec
from reproforge.core.oracle import ReplayOutcome
from reproforge.core.replay import ReplayEngine

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "sample_workload.json"
)


def test_openai_adapter_runs_through_replay_engine(monkeypatch):
    observed = {"seed": None, "request_seed": None}

    def handler(request):
        import json

        observed["request_seed"] = json.loads(request.content).get("seed")

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-integration",
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Integration test response.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 8},
            },
        )

    original = load_workload(FIXTURE_PATH).model_dump(mode="python")
    original["target"] = {
        "adapter": "openai_compatible",
        "config": {
            "base_url": "http://localhost:8000/v1",
            "model": "test-model",
        },
    }
    original["execution"]["seed"] = 42
    original["requests"] = [
        {
            "id": "http-request",
            "input": {"prompt": "Test the replay engine."},
            "parameters": {"temperature": 0},
        }
    ]

    workload = WorkloadSpec.model_validate(original)

    def adapter_factory(config, seed=None):
        observed["seed"] = seed
        return OpenAICompatibleAdapter(
            config,
            transport=httpx.MockTransport(handler),
            seed=seed,
        )

    monkeypatch.setattr(
        replay_module,
        "OpenAICompatibleAdapter",
        adapter_factory,
    )

    report = ReplayEngine().replay(workload)

    assert report.outcome is ReplayOutcome.PASS
    assert len(report.attempts) == 1
    assert report.attempts[0].outputs[0]["content"] == (
        "Integration test response."
    )
    assert report.attempts[0].outputs[0]["request_id"] == "http-request"
    assert observed["seed"] == 42
    assert observed["request_seed"] == 42
