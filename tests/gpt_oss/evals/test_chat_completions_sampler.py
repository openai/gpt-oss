from unittest.mock import patch

import httpx
import pytest


def test_bad_request_does_not_pass_basic_eval():
    openai = pytest.importorskip("openai")
    pytest.importorskip("jinja2")
    pytest.importorskip("numpy")
    pytest.importorskip("tqdm")
    from gpt_oss.evals.basic_eval import BasicEval
    from gpt_oss.evals.chat_completions_sampler import ChatCompletionsSampler

    request = httpx.Request("POST", "https://example.org/v1/chat/completions")
    with patch("gpt_oss.evals.chat_completions_sampler.OpenAI") as client:
        create = client.return_value.chat.completions.create
        create.side_effect = openai.BadRequestError(
            "Invalid request", response=httpx.Response(400, request=request), body=None
        )
        result = BasicEval()(ChatCompletionsSampler())

    create.assert_called_once()
    assert result.score == 0.0
    assert result.metrics["chars"] == 0
