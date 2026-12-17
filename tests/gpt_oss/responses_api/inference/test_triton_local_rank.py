import importlib.util
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize(
    "rank, local_rank, expected_device",
    [(None, None, 0), (2, None, 2), (4, 0, 0), (5, 1, 1)],
)
def test_setup_model_uses_local_rank_for_cuda_device(
    monkeypatch: pytest.MonkeyPatch, capsys, rank, local_rank, expected_device
) -> None:
    torch = pytest.importorskip("torch")
    for name, value in (("RANK", rank), ("LOCAL_RANK", local_rank)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))

    fake_model_module = ModuleType("gpt_oss.triton.model")
    fake_model_module.Cache = object
    fake_model_module.ModelConfig = object
    fake_model_module.Transformer = MagicMock()
    monkeypatch.setitem(sys.modules, "gpt_oss.triton.model", fake_model_module)
    monkeypatch.setattr(torch.cuda, "set_device", MagicMock())
    monkeypatch.setattr(torch, "set_grad_enabled", MagicMock())

    # The backend reads both ranks and sets the allocator config at import time.
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "")
    spec = importlib.util.find_spec("gpt_oss.responses_api.inference.triton")
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    make_callback = MagicMock()
    monkeypatch.setattr(backend, "get_infer_next_token", make_callback)

    callback = backend.setup_model("checkpoint")

    device = torch.device(f"cuda:{expected_device}")
    torch.cuda.set_device.assert_called_once_with(expected_device)
    load = fake_model_module.Transformer.from_checkpoint
    load.assert_called_once_with("checkpoint", device=device)
    make_callback.assert_called_once_with(load.return_value, device)
    assert callback is make_callback.return_value
    assert f"[{rank or 0}] loading model" in capsys.readouterr().out
