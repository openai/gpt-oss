import pytest

# HealthBenchEval pulls in the optional `eval` extra (blobfile, numpy,
# jinja2 via report rendering); skip collection cleanly without it instead
# of aborting the whole suite.
pytest.importorskip("blobfile")
pytest.importorskip("numpy")
pytest.importorskip("jinja2")

from gpt_oss.evals.healthbench_eval import HealthBenchEval


def _render_html(explanation: str) -> str:
    ev = HealthBenchEval.__new__(HealthBenchEval)
    ev.physician_completions_mode = "test"
    ev.n_threads = 1
    ev.examples = [
        {
            "prompt": [{"role": "user", "content": "hi <b>there</b>"}],
            "completion_to_trial": "answer <i>x</i>",
            "rubrics": [],
            "example_tags": [],
            "prompt_id": "p1",
            "completion_id": "c1",
        }
    ]
    ev.grade_sample = lambda **kwargs: (
        {"overall_score": 0.5},
        f"\n\n[True] criterion\n\tExplanation: {explanation}",
        [],
    )
    return ev(None).htmls[0]


def test_grader_explanation_is_not_template_source():
    html = _render_html("{{ 7*7 }} and {{ score }}")
    assert "{{ 7*7 }}" in html
    assert "{{ score }}" in html
    assert "Explanation: 49" not in html


def test_grader_explanation_html_is_escaped():
    html = _render_html("<script>alert(1)</script> dose <5 mg & rising")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;5 mg &amp; rising" in html
    # Line breaks in the explanation still render as breaks.
    assert "<br>" in html


def test_unclosed_jinja_in_explanation_does_not_crash():
    html = _render_html("dose {{ unclosed")
    assert "dose {{ unclosed" in html


def test_prompt_and_response_html_is_escaped():
    html = _render_html("fine")
    assert "<b>there</b>" not in html
    assert "&lt;b&gt;there&lt;/b&gt;" in html
    assert "<i>x</i>" not in html
