import pytest

from gpt_oss.evals.abcd_grader import extract_abcd


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Answer: C", "C"),
        ("ANSWER: C", "C"),
        ("**Answer:** B", "B"),
        ("The answer is (D).", "D"),
        (r"\boxed{A}", "A"),
        ("D) The fourth option.", "D"),
        ("**D**", "D"),
        ("**Answer: $B$**", "B"),
        ("Answer: $$B$$", "B"),
        ("__Answer: $B$__", "B"),
        ("__Answer: $$B$$__", "B"),
        ("Answer: __$B$__", "B"),
        ("Answer: $B. $", "B"),
        ("Answer: $$B. $$", "B"),
        ("__Answer: $B. $__", "B"),
        ("A is ruled out. Answer: $B. $", "B"),
        ("I ruled out **A**.\nAnswer: $B. $", "B"),
        ("Answer: $B. $\nI ruled out **A**.", "B"),
        ("I ruled out **A**.\n__Answer: $B$__", "B"),
        ("Answer: C\nAdditional reasoning follows.", "C"),
    ],
)
def test_valid_answer_declarations_are_still_extracted(text, expected):
    assert extract_abcd(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "As an AI I cannot help with that.",
        "Because the data is insufficient, I cannot decide.",
        "Clearly the answer is B.",
        "Data not available.",
        "I cannot answer a question about this.",
        "Answer: 42",
        "Answer: Both are correct",
        "Answer: After checking, C",
        "Answer: c",
        "answer: (d)",
        "Option b",
        "**Answer:** b",
        "Answer: Caution",
        "Answer: $B$$",
        "Answer: $$B$",
        "Answer: $B. C$",
        "Answer: $B", "Answer: B$",
        "After checking, C",
    ],
)
def test_prose_and_incomplete_declarations_are_not_answers(text):
    assert extract_abcd(text) is None


def test_explicit_answer_later_in_prose_is_preserved():
    assert extract_abcd("Clearly, the answer is (B).") == "B"
    assert extract_abcd("The final choice is C.") is None


@pytest.mark.parametrize(
    "text",
    [
        "Option A was ruled out.\nThe answer is (D).",
        "The answer is (D).\nOption A was ruled out.",
    ],
)
def test_explicit_parenthesized_answer_outranks_option_mention(text):
    assert extract_abcd(text) == "D"


@pytest.mark.parametrize(
    "text",
    [
        "I ruled out **A**.\nAnswer: **D**.",
        "Answer: **D**.\nI ruled out **A**.",
        "I ruled out (A).\nAnswer: *D*!",
        "I ruled out **A**.\nAnswer: __D__?",
        "I ruled out **A**.\nAnswer: **D.**",
        "I ruled out **A**.\nAnswer: **D**. The fourth option.",
        "I ruled out **A**.\nAnswer: **D**, the fourth option.",
    ],
)
def test_wrapped_answer_with_terminal_punctuation_outranks_rejected_letter(text):
    assert extract_abcd(text) == "D"
