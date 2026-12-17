"""Exercise the CLI without downloading datasets or calling a model."""

import io
import sys
from unittest.mock import Mock

import pytest

# The lightweight selection tests also run without the optional eval extra.
for dependency in ("pandas", "openai", "jinja2", "tqdm", "blobfile"):
    pytest.importorskip(dependency)

from gpt_oss.evals import __main__ as cli, healthbench_eval  # noqa: E402


@pytest.mark.parametrize("name,constructor", [("aime25", "AIME25Eval"), ("gpqa", "GPQAEval")])
@pytest.mark.parametrize(
    "args,count,repeats,fixed_gpqa_example",
    [
        ([], None, 8, False),
        (["--examples", "0"], None, 8, False),
        (["--examples", "2"], 2, 1, False),
        (["--debug"], 5, 1, True),
        (["--debug", "--examples", "0"], 5, 1, False),
    ],
)
def test_cli_example_selection(
    monkeypatch, name, constructor, args, count, repeats, fixed_gpqa_example
):
    monkeypatch.setattr(sys, "argv", ["evals", "--eval", name, *args])
    monkeypatch.setattr(cli, "ResponsesSampler", Mock())
    monkeypatch.setattr(cli, "ChatCompletionsSampler", Mock())
    # Stop at construction, before the eval can load its dataset.
    build_eval = Mock(side_effect=StopIteration)
    monkeypatch.setattr(cli, constructor, build_eval)

    with pytest.raises(StopIteration):
        cli.main()

    kwargs = build_eval.call_args.kwargs
    assert kwargs["num_examples"] == count
    assert kwargs["n_repeats"] == repeats
    if name == "gpqa":
        assert kwargs["debug"] is fixed_gpqa_example


def test_help_explains_zero_examples(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evals", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "0 runs the full evaluation" in help_text
    assert "debug sample size" in help_text


@pytest.mark.parametrize(
    "profile, path",
    [
        ("healthbench", healthbench_eval.INPUT_PATH),
        ("healthbench_hard", healthbench_eval.INPUT_PATH_HARD),
        ("healthbench_consensus", healthbench_eval.INPUT_PATH_CONSENSUS),
    ],
)
@pytest.mark.parametrize(
    "args, expected",
    [
        ([], 12),
        (["--examples", "0"], 12),
        (["--examples", "2"], 2),
        (["--debug"], 10),
        (["--debug", "--examples", "0"], 10),
        (["--debug", "--examples", "2"], 2),
    ],
)
def test_healthbench_cli_selects_rows(monkeypatch, profile, path, args, expected):
    monkeypatch.setattr(sys, "argv", ["evals", "--eval", profile, *args])
    monkeypatch.setattr(cli, "ResponsesSampler", Mock())
    monkeypatch.setattr(cli, "ChatCompletionsSampler", Mock())
    reader = Mock(return_value=io.BytesIO(b'{"rubrics": []}\n' * 12))
    monkeypatch.setattr(healthbench_eval.bf, "BlobFile", reader)

    # Let the real constructor select rows, then stop before sampling or grading.
    def stop_before_sampling(evaluation, sampler):
        assert len(evaluation.examples) == expected
        raise StopIteration

    monkeypatch.setattr(cli.HealthBenchEval, "__call__", stop_before_sampling)
    with pytest.raises(StopIteration):
        cli.main()
    reader.assert_called_once_with(path, "rb")
