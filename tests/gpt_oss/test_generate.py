import runpy
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from gpt_oss import tokenizer


@pytest.mark.parametrize(
    "backend, module",
    [
        ("torch", "gpt_oss.torch.model"),
        ("triton", "gpt_oss.triton.model"),
        ("vllm", "gpt_oss.vllm.token_generator"),
    ],
)
@pytest.mark.parametrize(
    "limit_args, expected", [([], 0), (["--limit", "0"], 0), (["--limit", "2"], 2)]
)
def test_generate_passes_integer_limit_to_backend(
    monkeypatch, backend, module, limit_args, expected
) -> None:
    fake_utils = ModuleType("gpt_oss.torch.utils")
    fake_utils.init_distributed = lambda: "device"
    fake_model = ModuleType(module)
    fake_model.TokenGenerator = Mock()
    generate = fake_model.TokenGenerator.return_value.generate
    generate.return_value = [(7, -0.1)]
    monkeypatch.setitem(sys.modules, "gpt_oss.torch.utils", fake_utils)
    monkeypatch.setitem(sys.modules, module, fake_model)
    monkeypatch.setattr(tokenizer, "get_tokenizer", lambda: Mock(eot_token=999))
    monkeypatch.setattr(
        sys, "argv", ["generate", "checkpoint", "--backend", backend, *limit_args]
    )

    runpy.run_module("gpt_oss.generate", run_name="__main__")

    generate.assert_called_once()
    limit = generate.call_args.kwargs["max_tokens"]
    assert type(limit) is int
    assert limit == expected
