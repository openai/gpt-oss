from contextvars import Context

from gpt_oss.responses_api.inference import stub


def test_new_request_restarts_fake_token_sequence(monkeypatch) -> None:
    monkeypatch.setattr(stub.time, "sleep", lambda delay: None)
    infer = stub.setup_model("unused")
    assert infer([], new_request=True) == stub.fake_tokens[0]
    assert infer([stub.fake_tokens[0]]) == stub.fake_tokens[1]
    assert infer([], new_request=True) == stub.fake_tokens[0]


def test_interleaved_requests_have_independent_positions(monkeypatch) -> None:
    monkeypatch.setattr(stub.time, "sleep", lambda delay: None)
    infer = stub.setup_model("unused")

    # Each async request runs in its own context, sharing the same callback.
    first, second = Context(), Context()
    a = [first.run(infer, [], new_request=True)]
    a.append(first.run(infer, a))
    b = [second.run(infer, [], new_request=True)]
    a.append(first.run(infer, a))
    b.append(second.run(infer, b))

    assert a == stub.fake_tokens[:3]
    assert b == stub.fake_tokens[:2]


def test_stub_wraps_after_the_last_token(monkeypatch) -> None:
    monkeypatch.setattr(stub.time, "sleep", lambda delay: None)
    infer = stub.setup_model("unused")
    tokens = []
    for _ in range(len(stub.fake_tokens) + 1):
        tokens.append(infer(tokens, new_request=not tokens))
    assert tokens == stub.fake_tokens + stub.fake_tokens[:1]
