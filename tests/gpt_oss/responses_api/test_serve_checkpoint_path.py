import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpt_oss.responses_api import serve
from gpt_oss.responses_api.inference import stub


def test_resolve_checkpoint_path_expands_user_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert serve.resolve_checkpoint_path("~/model") == str(tmp_path / "model")


def test_resolve_checkpoint_path_preserves_absolute_path(tmp_path: Path) -> None:
    checkpoint = str(tmp_path / "model")

    assert serve.resolve_checkpoint_path(checkpoint) == checkpoint


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], "~/model"),
        (["--checkpoint", "~/models/demo checkpoint"], "~/models/demo checkpoint"),
        (["--checkpoint", "demo-org/demo-model"], "demo-org/demo-model"),
    ],
)
def test_launcher_passes_checkpoint_to_backend(monkeypatch, tmp_path, args, expected):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["serve", "--inference-backend", "stub", *args])
    setup_model = Mock()
    monkeypatch.setattr(stub, "setup_model", setup_model)
    monkeypatch.setattr(serve, "load_harmony_encoding", Mock())
    monkeypatch.setattr(serve, "create_api_server", Mock())
    monkeypatch.setattr(serve.uvicorn, "run", Mock())

    serve.main()

    if expected.startswith("~/"):
        expected = str(tmp_path / expected[2:])
    setup_model.assert_called_once_with(expected)
