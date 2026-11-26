"""Local inference through Ollama's documented REST API (``POST /api/chat``).

Uses ``stream: false`` and passes the answer JSON schema in ``format`` (Ollama's
structured-output feature). Temperature and output length go in ``options``.
"""

from __future__ import annotations

from typing import Any

import httpx

from groundediq.errors import ProviderResponseError, ProviderTimeoutError, ProviderUnavailableError
from groundediq.llm.base import ChatMessage, ProviderHealth


class OllamaProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_seconds: float,
        temperature: float = 0.0,
        max_output_tokens: int = 800,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_output_tokens
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            transport=transport,
        )

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_remote(self) -> bool:
        return False

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str:
        payload = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "format": schema,
            "options": {"temperature": self._temperature, "num_predict": self._max_tokens},
        }
        try:
            resp = self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("ollama request timed out") from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(
                f"ollama unreachable: {type(exc).__name__}",
                public_message=(
                    f"Ollama is not reachable at {self._base_url}. Start it with `ollama serve`."
                ),
            ) from exc
        if resp.status_code == 404:
            raise ProviderUnavailableError(
                "ollama model not found",
                public_message=(
                    f"Ollama model '{self._model}' is not available. "
                    f"Run `ollama pull {self._model}`."
                ),
            )
        if resp.status_code >= 400:
            raise ProviderUnavailableError(f"ollama returned HTTP {resp.status_code}")
        try:
            content = resp.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderResponseError("unexpected ollama response shape") from exc
        if not isinstance(content, str):
            raise ProviderResponseError("ollama content is not a string")
        return content

    def health(self) -> ProviderHealth:
        try:
            resp = self._client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            names = {m.get("name") for m in resp.json().get("models", [])}
        except (httpx.HTTPError, ValueError) as exc:
            return ProviderHealth(
                False, f"Ollama unreachable at {self._base_url} ({type(exc).__name__})"
            )
        candidates = {self._model, f"{self._model}:latest"}
        if names & candidates:
            return ProviderHealth(True, f"model {self._model} available")
        return ProviderHealth(
            False, f"model {self._model} not pulled (run `ollama pull {self._model}`)"
        )
