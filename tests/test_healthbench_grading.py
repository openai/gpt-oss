from unittest.mock import Mock

import pytest

from gpt_oss.evals.types import SamplerResponse


def grade_one(grader):
    for dependency in ("blobfile", "numpy", "jinja2", "tqdm", "openai"):
        pytest.importorskip(dependency, reason="HealthBench requires the eval extra")
    from gpt_oss.evals.healthbench_eval import HealthBenchEval, RubricItem

    # Exercise the threaded grading path without downloading the dataset.
    evaluator = HealthBenchEval.__new__(HealthBenchEval)
    evaluator.grader_model = grader
    return evaluator.grade_sample(
        prompt=[{"role": "user", "content": "Reply with a number."}],
        response_text="42",
        example_tags=[],
        rubric_items=[RubricItem("The answer is numeric.", 2, ["format"])],
    )


def response(text):
    return SamplerResponse(
        response_text=text, response_metadata={}, actual_queried_message_list=[]
    )


@pytest.mark.parametrize("malformed", ["null", "42", '["criteria_met"]', "bad JSON"])
def test_invalid_grade_can_recover(malformed):
    grader = Mock(
        side_effect=[
            response(malformed),
            response('```json\n{"criteria_met": true, "explanation": "OK"}\n```'),
        ]
    )
    metrics, _, grades = grade_one(grader)
    assert grader.call_count == 2
    assert metrics["overall_score"] == metrics["format"] == 1
    assert grades[0]["explanation"] == "OK"


def test_false_is_a_valid_grade_and_retries_use_the_original_prompt():
    prompts = []

    def grader(messages):
        prompts.append(list(messages))
        if len(prompts) == 1:
            messages.append({"role": "assistant", "content": "unfinished"})
            return response('{"criteria_met": "false"}')
        return response('{"criteria_met": false}')

    metrics, _, grades = grade_one(grader)
    assert len(prompts) == 2
    assert prompts[0] == prompts[1]
    assert metrics["overall_score"] == 0
    assert grades[0]["criteria_met"] is False


@pytest.mark.parametrize(
    "invalid", ["No response (bad request).", "{}", '{"criteria_met": 1}']
)
def test_persistent_grading_failure_is_bounded(invalid):
    # A fourth call fails immediately even if the retry loop is unbounded.
    grader = Mock(side_effect=[response(invalid)] * 3 + [AssertionError("extra call")])
    with pytest.raises(RuntimeError, match="3 attempts"):
        grade_one(grader)
    assert grader.call_count == 3
