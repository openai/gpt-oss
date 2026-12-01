import builtins
import json
import sys
import tempfile
from pathlib import Path

import pytest


@pytest.mark.parametrize("sampler", ["responses", "chat_completions"])
def test_basic_eval_writes_artifacts_to_configured_temp_dir(
    monkeypatch, tmp_path, sampler
):
    pytest.importorskip("blobfile")
    pytest.importorskip("pandas")
    pytest.importorskip("jinja2")
    pytest.importorskip("tqdm")
    pytest.importorskip("openai")

    from gpt_oss.evals import __main__ as cli
    from gpt_oss.evals.types import SamplerResponse

    class OfflineSampler:
        def __init__(self, **kwargs):
            pass

        def _pack_message(self, role, content):
            return {"role": role, "content": content}

        def __call__(self, messages):
            return SamplerResponse("你好，café", messages, {})

    output = tmp_path / "评估 reports"
    output.mkdir()
    monkeypatch.setenv("TMPDIR", str(output))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(cli, "ResponsesSampler", OfflineSampler)
    monkeypatch.setattr(cli, "ChatCompletionsSampler", OfflineSampler)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpt_oss.evals",
            "--eval",
            "basic",
            "--model",
            "org/demo-model",
            "--reasoning-effort",
            "low",
            "--sampler",
            sampler,
        ],
    )

    def only_open_in_output(path, *args, **kwargs):
        assert Path(path).parent == output
        return builtins.open(path, *args, **kwargs)

    monkeypatch.setattr(cli, "open", only_open_in_output, raising=False)

    summary = cli.main()

    assert len(list(output.iterdir())) == 3
    (report,) = output.glob("basic_org__demo-model-low_*.html")
    (full_results,) = output.glob("*_allresults.json")
    (metrics,) = set(output.glob("*.json")) - {full_results}
    assert "你好，café" in report.read_text(encoding="utf-8")
    result = json.loads(full_results.read_text(encoding="utf-8"))
    assert result["convos"][0][-1]["content"] == "你好，café"
    assert json.loads(metrics.read_text(encoding="utf-8"))["score"] == 1.0
    assert summary[0]["metric"] == 1.0
