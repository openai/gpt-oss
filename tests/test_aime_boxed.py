import pytest


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (r"\boxed{1,234}", "1,234"),
        (r"\boxed{wrong,234}", "wrong,234"),
        (r"\framebox{ 12,34 }", "12,34"),
        (r"\boxed{234}", "234"),
        (r"\boxed{ 007 }", "007"),
        (r"\boxed{1} then \framebox{42}", "42"),
        ("First 12, then 34", "34"),
    ],
)
def test_extract_boxed_text(response, expected):
    for dependency in ("pandas", "jinja2", "numpy", "tqdm"):
        pytest.importorskip(dependency)

    from gpt_oss.evals.aime_eval import extract_boxed_text

    assert extract_boxed_text(response) == expected
