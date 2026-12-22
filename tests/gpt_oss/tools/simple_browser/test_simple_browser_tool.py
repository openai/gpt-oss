from unittest.mock import Mock

import pytest

from gpt_oss.tools.simple_browser import simple_browser_tool as browser
from gpt_oss.tools.simple_browser.backend import Backend
from gpt_oss.tools.simple_browser.page_contents import PageContents


@pytest.mark.asyncio
async def test_open_reuses_wrapped_page_lines(monkeypatch):
    wrap = Mock(wraps=browser.wrap_lines)
    monkeypatch.setattr(browser, "wrap_lines", wrap)
    url = "https://example.invalid/page"

    def make_tool():
        tool = browser.SimpleBrowserTool(backend=Backend(source="web"))
        tool.tool_state.add_page(
            PageContents(url=url, title="Page", text="first\nsecond", urls={})
        )
        return tool

    async def view(tool, loc=0):
        messages = [m async for m in tool.open(id=-1, loc=loc, num_lines=1)]
        return messages[0].content[0].text

    tool = make_tool()
    assert "L0: first" in await view(tool)
    assert "L1: second" in await view(tool, 1)
    assert wrap.call_count == 1

    tool.tool_state.add_page(
        PageContents(url=url, title="Page", text="refreshed", urls={})
    )
    assert "L0: refreshed" in await view(tool)
    assert wrap.call_count == 2

    other = make_tool()
    assert "L0: first" in await view(other)
    assert wrap.call_count == 3
