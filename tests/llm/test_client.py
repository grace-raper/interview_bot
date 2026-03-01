from typing import Any

import httpx
import pytest

from llm.client import LLMClient
from shared.config import LLMConfig


def _client(max_retries: int = 2):
    cfg = LLMConfig(
        provider="replicate",
        model="gpt-4.1-mini",
        base_url="https://api.test/v1",
        max_tokens=100,
        timeout_seconds=5,
        max_retries=max_retries,
    )
    return cfg


def _transport(responses):
    async def handler(request: httpx.Request) -> httpx.Response:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, json_body = item
        return httpx.Response(status, json=json_body)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_happy_path_returns_content():
    cfg = _client()
    responses = [(200, {"choices": [{"message": {"content": "ok"}}]})]
    transport = _transport(responses)
    client = LLMClient(cfg, api_key="key", transport=transport)
    client._base_url = "https://api.test"
    content = await client.complete("sys", "user")
    assert content == "ok"


@pytest.mark.asyncio
async def test_retries_and_raises_on_http_errors():
    cfg = _client(max_retries=2)
    responses = [
        (500, {"error": "server"}),
        (500, {"error": "server"}),
    ]
    client = LLMClient(cfg, api_key="key", transport=_transport(responses))
    client._base_url = "https://api.test"
    with pytest.raises(RuntimeError):
        await client.complete("sys", "user")


@pytest.mark.asyncio
async def test_retries_and_raises_on_connect_timeout():
    cfg = _client(max_retries=2)
    responses: list[Any] = [httpx.ConnectError("boom", request=httpx.Request("POST", "https://api.test")), httpx.TimeoutException("timeout")]
    client = LLMClient(cfg, api_key="key", transport=_transport(responses))
    client._base_url = "https://api.test"
    with pytest.raises(RuntimeError):
        await client.complete("sys", "user")


@pytest.mark.asyncio
async def test_max_retries_respected():
    cfg = _client(max_retries=1)
    responses = [
        (500, {"error": "server"}),
        (200, {"choices": [{"message": {"content": "ok"}}]}),
    ]
    client = LLMClient(cfg, api_key="key", transport=_transport(responses))
    client._base_url = "https://api.test"
    with pytest.raises(RuntimeError):
        await client.complete("sys", "user")
    # Only one attempt should have been consumed
    assert len(responses) == 1


@pytest.mark.asyncio
async def test_request_body_and_headers(monkeypatch):
    cfg = _client(max_retries=1)
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        body = httpx.Request("POST", "x", content=request.content).json()
        captured["body"] = body
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = LLMClient(cfg, api_key="key", transport=httpx.MockTransport(handler))
    client._base_url = "https://api.test"
    content = await client.complete("sys", "user")

    assert content == "ok"
    assert captured["url"] == "https://api.test/chat/completions"
    assert captured["body"]["model"] == "gpt-4.1-mini"
    assert captured["body"]["max_tokens"] == 100
    assert captured["body"]["stream"] is False
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["messages"][1]["role"] == "user"
    assert captured["headers"]["authorization"].startswith("Bearer ")
