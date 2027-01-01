import json
import sys
import types
from pathlib import Path

import pytest

CLIENT_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "streamlit"
    / "streamlit_chat.py"
)


class _SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    __setattr__ = dict.__setitem__


class _Sidebar:
    def segmented_control(
        self, label, options, selection_mode=None, default=None
    ):
        return default if default is not None else options[0]

    def text_area(self, label, value=None):
        return value

    def radio(self, label, options, index=0):
        return options[index]

    def toggle(self, label, value=False):
        return value

    def slider(self, label, min_value=0, max_value=1, value=0, step=1):
        return value

    def divider(self):
        pass

    def subheader(self, label):
        pass

    def code(self, *args, **kwargs):
        pass


class _Placeholder:
    def __init__(self):
        self.value = None

    def markdown(self, value):
        self.value = value


class _ChatMessage:
    def __init__(self):
        self.placeholder = _Placeholder()

    def empty(self):
        return self.placeholder


class _Container:
    def __init__(self):
        self.chat_messages = []

    def chat_message(self, role, avatar=None):
        message = _ChatMessage()
        self.chat_messages.append((role, message))
        return message


class _FakeResponse:
    def __init__(self, events):
        self._lines = [f"data: {json.dumps(event)}" for event in events]

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)


def _load_client(monkeypatch):
    st = types.ModuleType("streamlit")
    st.session_state = _SessionState()
    st.sidebar = _Sidebar()
    st.query_params = {}
    st.title = lambda *args, **kwargs: None
    st.chat_input = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "streamlit", st)

    module = types.ModuleType("streamlit_chat_under_test")
    module.__file__ = str(CLIENT_PATH)
    source = CLIENT_PATH.read_text(encoding="utf-8")
    exec(compile(source, str(CLIENT_PATH), "exec"), module.__dict__)
    return module, st


def _stream_events(terminal_type, item):
    return [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"id": item["id"], "type": "message", "role": "assistant"},
        },
        {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "item_id": item["id"],
            "delta": item["content"][0]["text"],
        },
        {
            "type": terminal_type,
            "response": {
                "id": "resp_test",
                "status": item["status"],
                "output": [item],
            },
        },
    ]


def _user_message():
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Count"}],
    }


@pytest.mark.parametrize(
    ("terminal_type", "status"),
    [
        ("response.completed", "completed"),
        ("response.incomplete", "incomplete"),
    ],
)
def test_terminal_stream_event_is_retained(
    monkeypatch, terminal_type, status
):
    client, st = _load_client(monkeypatch)
    st.session_state.messages.append(_user_message())
    item = {
        "id": "msg_terminal",
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": "Assistant reply"}],
    }
    followup_item = {
        "id": "msg_followup",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Follow-up"}],
    }
    events = [
        _stream_events(terminal_type, item),
        _stream_events("response.completed", followup_item),
    ]
    posted = []

    def fake_post(url, json=None, stream=False):
        posted.append(list(json["input"]))
        return _FakeResponse(events.pop(0))

    monkeypatch.setattr(client.requests, "post", fake_post)

    container = _Container()
    client.run(container)

    assert st.session_state.messages[-1] == item
    assert container.chat_messages[0][1].placeholder.value == "Assistant reply"
    assert posted[0] == [_user_message()]

    client.run(_Container())

    assert posted[1][-1] == item
