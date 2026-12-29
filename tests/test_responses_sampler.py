from unittest.mock import Mock

import pytest

pytest.importorskip("openai")

from openai.types.responses import (
    Response,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)

from gpt_oss.evals.responses_sampler import ResponsesSampler


def test_reasoning_item_without_content_does_not_retry(monkeypatch):
    reasoning = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
    message = ResponseOutputMessage(
        id="msg_1",
        role="assistant",
        type="message",
        status="completed",
        content=[ResponseOutputText(type="output_text", text="42", annotations=[])],
    )
    client = Mock()
    client.responses.create.return_value = Response.model_construct(
        output=[reasoning, message], usage=None
    )
    monkeypatch.setattr("gpt_oss.evals.responses_sampler.OpenAI", lambda **kwargs: client)

    def unexpected_retry(_):
        pytest.fail("A successful response should not be retried")

    monkeypatch.setattr("gpt_oss.evals.responses_sampler.time.sleep", unexpected_retry)
    sampler = ResponsesSampler(model="gpt-oss-20b", reasoning_model=True)
    prompt = [{"role": "user", "content": "What is 6 times 7?"}]
    result = sampler(prompt)

    client.responses.create.assert_called_once()
    assert result.response_text == "42"
    assert result.actual_queried_message_list == [
        {"role": "user", "content": "What is 6 times 7?"}
    ]
