from collections.abc import Iterator
from unittest.mock import AsyncMock

import pytest
import tiktoken
from gpt_oss.tools.simple_browser import simple_browser_tool as browser
from gpt_oss.tools.simple_browser.backend import Backend
from gpt_oss.tools.simple_browser.page_contents import PageContents


@pytest.fixture(params=["bytes", "characters"])
def toy_encoding(request, monkeypatch) -> Iterator[tiktoken.Encoding]:
    ranks = {bytes([i]): i for i in range(256)}
    if request.param == "characters":
        ranks["你".encode()] = 256
    encoding = tiktoken.Encoding(
        name=f"browser_test_{request.param}",
        pat_str=r"(?s).",
        mergeable_ranks=ranks,
        special_tokens={},
    )

    def get_encoding(name):
        # Fail instead of fetching a pretrained vocabulary if the test uses one.
        assert name == encoding.name
        return encoding

    monkeypatch.setattr(tiktoken, "get_encoding", get_encoding)
    browser._tiktoken_vocabulary_lengths.cache_clear()
    browser.max_chars_per_token.cache_clear()
    try:
        yield encoding
    finally:
        browser._tiktoken_vocabulary_lengths.cache_clear()
        browser.max_chars_per_token.cache_clear()


@pytest.mark.parametrize(
    ("text", "byte_offsets", "character_offsets"),
    [
        ("ab", [0, 1], [0, 1]),
        ("你b", [0, 0, 0, 1], [0, 1]),
        ("éb", [0, 0, 1], [0, 0, 1]),
    ],
)
def test_token_character_offsets(toy_encoding, text, byte_offsets, character_offsets):
    result = browser.get_tokens(text, toy_encoding.name)
    expected_offsets = (
        character_offsets if toy_encoding.name.endswith("characters") else byte_offsets
    )
    assert result.tokens == toy_encoding.encode(text, disallowed_special=())
    assert result.tok2idx == expected_offsets


def test_empty_text_keeps_initial_offset(toy_encoding):
    result = browser.get_tokens("", toy_encoding.name)
    assert result.tokens == []
    assert result.tok2idx == [0]


@pytest.mark.parametrize(
    ("budget", "byte_end", "character_end"),
    [
        (24, 1, 1),
        (25, 1, 2),
        (30, 1, 2),
        (63, 1, 2),
        (64, 1, 2),
        (65, 2, 2),
        (90, 2, 2),
    ],
)
def test_multibyte_page_boundary(toy_encoding, budget, byte_end, character_end):
    lines = ["你" * 20, "This is the next line."]
    expected_end = (
        character_end if toy_encoding.name.endswith("characters") else byte_end
    )
    # In the byte encoding, the first numbered line has 64 tokens. Budgets 63
    # and 64 exceed the page's character count, but still stop on that line.
    assert (
        browser.get_end_loc(0, -1, len(lines), lines, budget, toy_encoding.name)
        == expected_end
    )


@pytest.mark.parametrize(("budget", "expected_end"), [(24, 1), (25, 2)])
def test_ascii_page_boundary(toy_encoding, budget, expected_end):
    lines = ["a" * 20, "This is the next line."]
    assert (
        browser.get_end_loc(0, -1, len(lines), lines, budget, toy_encoding.name)
        == expected_end
    )


@pytest.mark.parametrize(
    ("loc", "num_lines", "expected_end"), [(0, 1, 1), (1, 1, 2), (1, 20, 3)]
)
def test_explicit_line_count(toy_encoding, loc, num_lines, expected_end):
    lines = ["first", "你" * 20, "third"]
    assert (
        browser.get_end_loc(loc, num_lines, len(lines), lines, 1, toy_encoding.name)
        == expected_end
    )


def test_empty_page_line(toy_encoding):
    assert browser.get_end_loc(0, -1, 1, [""], 0, toy_encoding.name) == 1


def test_surrogate_text_remains_supported(toy_encoding):
    assert browser.get_end_loc(0, -1, 1, ["\ud800"], 5, toy_encoding.name) == 1


@pytest.mark.asyncio
async def test_open_uses_multibyte_boundary_without_fetching(toy_encoding, monkeypatch):
    fetch = AsyncMock(side_effect=AssertionError("Unexpected backend request"))
    monkeypatch.setattr(Backend, "fetch", fetch)
    tool = browser.SimpleBrowserTool(
        backend=Backend(source="web"),
        encoding_name=toy_encoding.name,
        view_tokens=30,
    )
    tool.tool_state.add_page(
        PageContents(
            url="https://example.invalid/page",
            title="Toy page",
            text="你" * 20 + "\nThis is the next line.",
            urls={},
        )
    )

    messages = [message async for message in tool.open(id=-1, loc=0)]
    assert len(messages) == 1
    text = messages[0].content[0].text
    assert "L0: " + "你" * 20 in text
    if toy_encoding.name.endswith("characters"):
        assert "L1: This is the next line." in text
    else:
        assert "L1:" not in text
    fetch.assert_not_awaited()
