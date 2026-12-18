import json
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("models", [
    ["org/model", "org__model"],
    ["org__model", "org/model"],
    ["a/b/c", "a__b/c", "a/b__c", "a__b__c"],
])
def test_colliding_model_filenames(monkeypatch, tmp_path, models):
    for package in ("pandas", "numpy", "openai", "jinja2", "tqdm", "blobfile"):
        pytest.importorskip(package)

    from gpt_oss.evals import __main__ as cli
    from gpt_oss.evals.types import EvalResult

    scores = {model: index / len(models) for index, model in enumerate(models)}

    def evaluate(sampler):
        score = scores[sampler.model]
        return EvalResult(score, {}, [sampler.model], [], None)

    def open_output(filename, mode):
        return (tmp_path / Path(filename).name).open(mode)

    monkeypatch.setattr(cli, "open", open_output, raising=False)
    monkeypatch.setattr(cli, "ResponsesSampler", Mock)
    monkeypatch.setattr(cli, "ChatCompletionsSampler", Mock)
    monkeypatch.setattr(cli, "BasicEval", lambda: evaluate)
    monkeypatch.setattr("sys.argv", [
        "evals", "--model", ",".join(scores), "--eval", "basic",
        "--reasoning-effort", "low",
    ])

    summary = cli.main()

    assert [row["metric"] for row in summary] == list(scores.values())
    assert len({row["model_name"] for row in summary}) == len(models)
    reports = list(tmp_path.glob("*.html"))
    assert len(reports) == len(models)
    for report in reports:
        metrics = json.loads(report.with_suffix(".json").read_text())
        full = json.loads((tmp_path / f"{report.stem}_allresults.json").read_text())
        assert metrics["score"] == full["score"] == scores[full["htmls"][0]]
