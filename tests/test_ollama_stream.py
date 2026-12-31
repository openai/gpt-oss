import json
from threading import Event
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from gpt_oss.responses_api.api_server import create_api_server
from gpt_oss.responses_api.inference import ollama


@pytest.fixture
def ollama_stream(harmony_encoding, monkeypatch):
    monkeypatch.setattr(ollama, "load_harmony_encoding", lambda _: harmony_encoding)
    with patch.object(ollama.requests, "post") as post:
        response = post.return_value.__enter__.return_value
        yield response, ollama.setup_model("gpt-oss:20b")
        if ollama._stream_thread is not None:
            ollama._stream_thread.join(timeout=2)
        ollama._reset_stream_state()


@pytest.mark.parametrize(
    "chunks",
    [
        ["H", "ello"],
        ["भारत", "ीय"],
        [" Good", " mor", "ning", "!"],
        ["can't", " 👋🏽", "\n", "你好"],
        ["x <", " y", " <|not_a_token|>"],
        ["a<", "|cha", "nge"],
        ["trailing <|mess"],
        [],
    ],
)
def test_stream_preserves_text(ollama_stream, harmony_encoding, chunks):
    response, infer = ollama_stream
    response.iter_lines.return_value = [
        *(json.dumps({"response": chunk}) for chunk in chunks),
        '{"done": true}',
    ]
    first = infer([], new_request=True)
    assert ollama._stream_done.wait(timeout=2)
    assert ollama._stream_error is None
    tokens = [first, *ollama._token_buffer]
    assert tokens[-1] == ollama.EOS_TOKEN
    assert harmony_encoding.decode(tokens[:-1]) == "".join(chunks)


def test_partial_marker_at_eof(ollama_stream, harmony_encoding):
    response, infer = ollama_stream
    response.iter_lines.return_value = ['{"response":"x<|mess"}']
    first = infer([], new_request=True)
    assert ollama._stream_done.wait(timeout=2)
    assert harmony_encoding.decode([first, *ollama._token_buffer]) == "x<|mess"


def test_text_is_available_before_the_next_chunk(ollama_stream, harmony_encoding):
    response, infer = ollama_stream
    resume = Event()

    def lines():
        yield '{"response":"Hi<|cha"}'
        assert resume.wait(timeout=2)
        yield '{"response":"nnel|>","done":true}'

    response.iter_lines.return_value = lines()
    try:
        first = infer([], new_request=True)
        assert harmony_encoding.decode([first]) == "Hi"
    finally:
        resume.set()
    assert ollama._stream_done.wait(timeout=2)
    assert ollama._token_buffer == [
        *harmony_encoding.encode("<|channel|>", allowed_special="all"),
        ollama.EOS_TOKEN,
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_split_harmony_markers_and_text(ollama_stream, harmony_encoding, stream):
    response, infer = ollama_stream
    chunks = ["<|cha", "nnel|>final<", "|mess", "age|>H", "ello"]
    response.iter_lines.return_value = [
        json.dumps({"response": chunk, "done": i == len(chunks) - 1})
        for i, chunk in enumerate(chunks)
    ]
    with TestClient(create_api_server(infer, harmony_encoding)) as client:
        result = client.post("/v1/responses", json={"input": "Hi", "stream": stream})
    assert result.status_code == 200
    if stream:
        events = [
            json.loads(line.removeprefix("data: "))
            for line in result.iter_lines()
            if line.startswith("data: ")
        ]
        text = "".join(
            e["delta"] for e in events if e["type"] == "response.output_text.delta"
        )
        assert text == "Hello"
        assert events[-1]["type"] == "response.completed"
        data = events[-1]["response"]
    else:
        data = result.json()
    assert data["output"][0]["content"][0]["text"] == "Hello"


@pytest.mark.parametrize("ending", [["<|call|>"], ["<|ca", "ll|>"]])
def test_split_function_arguments(ollama_stream, harmony_encoding, ending):
    response, infer = ollama_stream
    chunks = [
        " to=functions.get_weather<|channel|>commentary json<|message|>",
        '{"city":"Par',
        'is"}',
        *ending,
    ]
    response.iter_lines.return_value = [
        *(json.dumps({"response": chunk}) for chunk in chunks),
        '{"done": true}',
    ]
    with TestClient(create_api_server(infer, harmony_encoding)) as client:
        result = client.post("/v1/responses", json={"input": "Weather?"})
    assert result.status_code == 200
    (call,) = result.json()["output"]
    assert call["type"] == "function_call"
    assert call["name"] == "get_weather"
    assert json.loads(call["arguments"]) == {"city": "Paris"}
