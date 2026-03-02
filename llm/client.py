from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import httpx

from shared.config import LLMConfig


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float


class LLMClient:
    def __init__(self, config: LLMConfig, api_key: str, transport: Optional[httpx.BaseTransport] = None):
        self._config = config
        self._api_key = api_key
        self._base_url = config.base_url.rstrip("/")
        self._transport = transport
        self._provider = (config.provider or "openai").lower()

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        """
        Makes an async OpenAI-compatible /chat/completions call.
        Returns the assistant message content string.
        Raises RuntimeError after max_retries exhausted.
        """
        if self._provider == "replicate":
            url = f"{self._base_url}/models/{self._config.model}/predictions"
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Prefer": "wait",
            }
            body = {
                "input": {
                    "prompt": user_prompt,
                    "system_prompt": system_prompt,
                    "max_tokens": self._config.max_tokens,
                }
            }
            parser = self._extract_replicate_output
        else:
            url = f"{self._base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            body = {
                "model": self._config.model,
                "max_tokens": self._config.max_tokens,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            parser = self._extract_content

        timeout = self._config.timeout_seconds
        for attempt in range(self._config.max_retries):
            try:
                async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as http:
                    resp = await http.post(url, json=body, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                return parser(data)
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                if attempt == self._config.max_retries - 1:
                    raise RuntimeError(
                        f"LLM unreachable after {self._config.max_retries} attempts: {exc}"
                    ) from exc
                # otherwise retry

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _extract_replicate_output(data: dict[str, Any]) -> str:
        output = data.get("output", "")
        if isinstance(output, list):
            return "".join(str(x) for x in output)
        return str(output)
