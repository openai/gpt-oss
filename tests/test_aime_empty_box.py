import pytest

for dependency in ("pandas", "jinja2", "numpy", "tqdm"):
    pytest.importorskip(dependency)

from gpt_oss.evals.aime_eval import extract_boxed_text


@pytest.mark.parametrize("command", ["boxed", "framebox"])
@pytest.mark.parametrize("draft", ["Draft: 42", r"\boxed{42}"])
@pytest.mark.parametrize("blank", ["", " ", "\n\t"])
def test_blank_final_box_does_not_reuse_draft(command, draft, blank):
    assert extract_boxed_text(rf"{draft} \{command}{{{blank}}}") == ""


def test_final_answer_selection():
    assert extract_boxed_text(r"\boxed{} then \framebox{ 007 }") == "007"
    assert extract_boxed_text("First 12, then 42") == "42"
