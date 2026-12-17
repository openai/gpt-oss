from unittest.mock import Mock

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("jinja2")
pytest.importorskip("tqdm")

from gpt_oss.evals.aime_eval import AIME25Eval
from gpt_oss.evals.gpqa_eval import GPQAEval


@pytest.mark.parametrize("evaluator", [AIME25Eval, GPQAEval])
def test_zero_examples_skips_dataset_and_sampler(monkeypatch, evaluator) -> None:
    def fail_read(*args, **kwargs):
        pytest.fail("empty evaluations should not read the dataset")

    monkeypatch.setattr(pd, "read_json", fail_read)
    monkeypatch.setattr(pd, "read_csv", fail_read)
    sampler = Mock()
    evaluation = evaluator(num_examples=0)
    result = evaluation(sampler)

    assert evaluation.examples == []
    assert result.score is None
    assert result.metrics == {}
    assert result.htmls == result.convos == []
    sampler.assert_not_called()


@pytest.mark.parametrize(
    "evaluator, reader", [(AIME25Eval, "read_json"), (GPQAEval, "read_csv")]
)
def test_negative_count_rejected_before_dataset_read(monkeypatch, evaluator, reader) -> None:
    monkeypatch.setattr(pd, reader, Mock(side_effect=AssertionError("unexpected read")))
    with pytest.raises(ValueError, match="non-negative"):
        evaluator(num_examples=-1)


@pytest.mark.parametrize("evaluator", [AIME25Eval, GPQAEval])
def test_full_and_positive_counts_still_load_examples(monkeypatch, evaluator) -> None:
    aime = pd.DataFrame([{"question": "q", "answer": "1"}])
    gpqa = pd.DataFrame([{"Question": "q1"}, {"Question": "q2"}])
    monkeypatch.setattr(pd, "read_json", lambda *args, **kwargs: aime)
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: gpqa)

    assert len(evaluator(num_examples=None, n_repeats=2).examples) == 4
    assert len(evaluator(num_examples=1, n_repeats=1).examples) == 1


def test_gpqa_debug_keeps_its_fixed_question(monkeypatch) -> None:
    question = "ESPRESSO spectrograph, please"
    frame = pd.DataFrame([{"Question": "other"}, {"Question": question}])
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: frame)

    evaluation = GPQAEval(debug=True, num_examples=0, n_repeats=1)

    assert [row["Question"] for row in evaluation.examples] == [question]
