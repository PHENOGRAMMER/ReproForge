import pytest

from reproforge.adapters.synthetic import (
    SyntheticAdapter,
    SyntheticInferenceError,
)
from reproforge.core.models import RequestSpec


def make_request(request_id: str, action: str, prompt: str | None = None):
    input_data = {"action": action}

    if prompt is not None:
        input_data["prompt"] = prompt

    return RequestSpec(
        id=request_id,
        input=input_data,
        parameters={},
    )


def test_four_stage_sequence_triggers_failure():
    adapter = SyntheticAdapter()

    assert adapter.execute(
        make_request("initialize", "initialize")
    )["status"] == "initialized"

    assert adapter.execute(
        make_request("load", "load")
    )["status"] == "loaded"

    assert adapter.execute(
        make_request("configure", "configure")
    )["status"] == "configured"

    with pytest.raises(
        SyntheticInferenceError,
        match="armed synthetic failure triggered",
    ):
        adapter.execute(
            make_request("trigger", "infer", "trigger")
        )


def test_missing_stage_does_not_trigger_failure():
    adapter = SyntheticAdapter()

    adapter.execute(make_request("initialize", "initialize"))

    # Configure cannot advance until load has completed.
    result = adapter.execute(
        make_request("configure", "configure")
    )
    assert result["status"] == "ignored"

    result = adapter.execute(
        make_request("trigger", "infer", "trigger")
    )

    assert result["content"] == "synthetic response: trigger"


def test_out_of_order_stages_do_not_trigger_failure():
    adapter = SyntheticAdapter()

    adapter.execute(make_request("load", "load"))
    adapter.execute(make_request("initialize", "initialize"))
    adapter.execute(make_request("configure", "configure"))

    result = adapter.execute(
        make_request("trigger", "infer", "trigger")
    )

    assert result["content"] == "synthetic response: trigger"


def test_original_arm_trigger_sequence_remains_compatible():
    adapter = SyntheticAdapter()

    adapter.execute(make_request("arm", "arm"))

    with pytest.raises(
        SyntheticInferenceError,
        match="armed synthetic failure triggered",
    ):
        adapter.execute(
            make_request("trigger", "infer", "trigger")
        )