import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_raw_chat_streams_split_utf8_tokens(harmony_encoding, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if sys.platform == "win32":
        monkeypatch.setitem(sys.modules, "readline", Mock())
    from gpt_oss import chat
    from gpt_oss.torch import model, utils

    prefix = "<|channel|>final<|message|>Ready"
    suffix = " বাংলা 🧪 🚀 𠮷<|return|>"
    tokens = harmony_encoding.encode(suffix, allowed_special="all")
    assert "".join(harmony_encoding.decode([t]) for t in tokens) != suffix

    def generate(prompt, stop_tokens):
        yield from harmony_encoding.encode(prefix, allowed_special="all")
        # The CLI should stream text as soon as it is complete.
        assert capsys.readouterr().out.endswith(prefix)
        yield from tokens

    monkeypatch.setattr(utils, "init_distributed", lambda: "cpu")
    monkeypatch.setattr(model, "TokenGenerator", lambda *args: SimpleNamespace(generate=generate))
    monkeypatch.setattr(chat, "get_user_input", Mock(side_effect=["Hello", EOFError]))
    args = SimpleNamespace(
        raw=True, backend="torch", checkpoint="unused", reasoning_effort="low",
        browser=False, python=False, apply_patch=False, developer_message="",
    )

    with pytest.raises(EOFError):
        chat.main(args)
    assert capsys.readouterr().out.startswith(suffix)
