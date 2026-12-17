import importlib.util
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def llm(monkeypatch):
    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = Mock()
    fake_vllm.SamplingParams = object
    fake_inputs = ModuleType("vllm.inputs")
    fake_inputs.TokensPrompt = object
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", fake_inputs)
    return fake_vllm.LLM


def load_backend():
    # Read TP anew without caching a backend bound to the fake vLLM classes.
    spec = importlib.util.find_spec("gpt_oss.responses_api.inference.vllm")
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    return backend


@pytest.mark.parametrize("value, expected", [(None, 2), ("1", 1), ("4", 4)])
def test_tp_environment_is_parsed_as_integer(monkeypatch, llm, value, expected):
    if value is None:
        monkeypatch.delenv("TP", raising=False)
    else:
        monkeypatch.setenv("TP", value)

    backend = load_backend()
    assert backend.load_model("checkpoint") is llm.return_value
    llm.assert_called_once()
    kwargs = llm.call_args.kwargs
    assert kwargs["model"] == "checkpoint"
    assert type(kwargs["tensor_parallel_size"]) is int
    assert kwargs["tensor_parallel_size"] == expected


@pytest.mark.parametrize("value", ["", " ", "four", "0", "-1"])
def test_invalid_tp_explains_default_before_engine_start(monkeypatch, llm, value):
    monkeypatch.setenv("TP", value)
    with pytest.raises(ValueError, match=r"TP.*positive integer.*unset.*2"):
        load_backend()
    llm.assert_not_called()
