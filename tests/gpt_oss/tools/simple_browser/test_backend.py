import pytest
from typing import Generator, Any
from unittest import mock
from aiohttp import ClientSession

from gpt_oss.tools.simple_browser.backend import ExaBackend, YouComBackend

class MockAiohttpResponse:
    """Mocks responses for get/post requests from async libraries."""

    def __init__(self, json: dict, status: int):
        self._json = json
        self.status = status

    async def json(self):
        return self._json

    async def __aexit__(self, exc_type, exc, tb):
        pass

    async def __aenter__(self):
        return self

def mock_os_environ_get(name: str, default: Any = "test_api_key"):
    assert name in ["YDC_API_KEY"]
    return default

def test_youcom_backend():
    backend = YouComBackend(source="web")
    assert backend.source == "web"

def test_youcom_backend_api_key_param():
    backend = YouComBackend(source="web", api_key="my_custom_key")
    assert backend.api_key == "my_custom_key"
    assert backend._get_api_key() == "my_custom_key"

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.get")
async def test_youcom_backend_search(mock_session_get):
    backend = YouComBackend(source="web")
    api_response = {
        "results": {
            "web": [
                {"title": "Web Result 1", "url": "https://www.example.com/web1", "snippets": "Web Result 1 snippets"},
                {"title": "Web Result 2", "url": "https://www.example.com/web2", "snippets": "Web Result 2 snippets"},
            ],
            "news": [
                {"title": "News Result 1", "url": "https://www.example.com/news1", "description": "News Result 1 description"},
                {"title": "News Result 2", "url": "https://www.example.com/news2", "description": "News Result 2 description"},
            ],
        }
    }
    with mock.patch("os.environ.get", wraps=mock_os_environ_get):
        mock_session_get.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.search(query="test", topn=10, session=session)
        assert result.title == "test"
        assert result.urls == {"0": "https://www.example.com/web1", "1": "https://www.example.com/web2", "2": "https://www.example.com/news1", "3": "https://www.example.com/news2"}

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.get")
async def test_youcom_backend_search_missing_results_key(mock_session_get):
    backend = YouComBackend(source="web")
    api_response = {"error": "rate limited"}
    with mock.patch("os.environ.get", wraps=mock_os_environ_get):
        mock_session_get.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.search(query="test", topn=10, session=session)
        assert result.title == "test"
        assert result.urls == {}

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.get")
async def test_youcom_backend_search_null_results(mock_session_get):
    backend = YouComBackend(source="web")
    api_response = {"results": None}
    with mock.patch("os.environ.get", wraps=mock_os_environ_get):
        mock_session_get.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.search(query="test", topn=10, session=session)
        assert result.title == "test"
        assert result.urls == {}

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.post")
async def test_youcom_backend_fetch(mock_session_get):
    backend = YouComBackend(source="web")
    api_response = [
        {"title": "Fetch Result 1", "url": "https://www.example.com/fetch1", "html": "<div>Fetch Result 1 text</div>"},
    ]
    with mock.patch("os.environ.get", wraps=mock_os_environ_get):
        mock_session_get.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.fetch(url="https://www.example.com/fetch1", session=session)
        assert result.title == "Fetch Result 1"
        assert result.text == "\nURL: https://www.example.com/fetch1\nFetch Result 1 text"


def mock_exa_environ_get(name: str, default: Any = "test_api_key"):
    assert name in ["EXA_API_KEY"]
    return default

def test_exa_backend():
    backend = ExaBackend(source="web")
    assert backend.source == "web"

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.post")
async def test_exa_backend_search(mock_session_post):
    backend = ExaBackend(source="web")
    api_response = {
        "results": [
            {"title": "Result 1", "url": "https://www.example.com/1", "summary": "Result 1 summary"},
            {"title": "Result 2", "url": "https://www.example.com/2", "summary": "Result 2 summary"},
        ]
    }
    with mock.patch("os.environ.get", wraps=mock_exa_environ_get):
        mock_session_post.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.search(query="test", topn=10, session=session)
        assert result.title == "test"
        assert result.urls == {"0": "https://www.example.com/1", "1": "https://www.example.com/2"}

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.post")
async def test_exa_backend_fetch(mock_session_post):
    backend = ExaBackend(source="web")
    api_response = {
        "results": [
            {"title": "Fetch Result 1", "url": "https://www.example.com/fetch1", "text": "<div>Fetch Result 1 text</div>"},
        ]
    }
    with mock.patch("os.environ.get", wraps=mock_exa_environ_get):
        mock_session_post.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.fetch(url="https://www.example.com/fetch1", session=session)
        assert result.title == "Fetch Result 1"
        assert result.text == "\nURL: https://www.example.com/fetch1\nFetch Result 1 text"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["exa", "youcom_web", "youcom_news"])
async def test_search_preserves_literal_result_fields(provider):
    url = "https://example.com/O'Reilly?book=python&edition=2"
    title = "Working with <string> & friends"
    summary = "Learn when to use <string>."
    item = {"url": url, "title": title}

    if provider == "exa":
        backend = ExaBackend(source="web", api_key="test_api_key")
        api_response = {"results": [{**item, "summary": summary}]}
        method = "post"
    else:
        backend = YouComBackend(source="web", api_key="test_api_key")
        if provider == "youcom_web":
            api_response = {"results": {"web": [{**item, "snippets": [summary]}]}}
        else:
            api_response = {"results": {"news": [{**item, "description": summary}]}}
        method = "get"

    with mock.patch.object(
        ClientSession, method, return_value=MockAiohttpResponse(api_response, 200)
    ):
        async with ClientSession() as session:
            result = await backend.search(query="test", topn=10, session=session)

    assert result.urls == {"0": url}
    assert title in result.text
    assert summary in result.text


    