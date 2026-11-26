"""Optional hosted inference through the xAI Responses API (``POST /v1/responses``).

Verified against docs.x.ai on 2026-10-10: base URL ``https://api.x.ai/v1``, bearer-token
authentication with ``XAI_API_KEY``, request body with ``model`` and an ``input`` array
of role/content messages, and ``store: false`` to opt out of server-side storage. The
response contains an ``output`` array whose ``message`` items hold ``output_text``
content parts. xAI labels Chat Completions as legacy, so it is not used.

Only documented request fields are sent; the JSON answer contract is enforced by the
prompt and then validated by application code, not trusted.

PRIVACY: selecting this provider sends the user's question and the retrieved evidence
chunks (text, paths, headings) to xAI. It is never selected implicitly.
"""

from __future__ import annotations

from typing import Any

import httpx

from groundediq.errors import (
    ConfigurationError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from groundediq.llm.base import ChatMessage, ProviderHealth


class GrokProvider:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        *,
        base_url: str = "https://api.x.ai/v1",
        timeout_seconds: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ConfigurationError(
                "LLM_PROVIDER=grok but XAI_API_KEY is not set",
                public_message="Grok is selected but XAI_API_KEY is not configured.",
            )
        if not base_url.startswith("https://"):
            raise ConfigurationError("XAI_BASE_URL must use https")
        self._model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    @property
    def name(self) -> str:
        return "grok"

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_remote(self) -> bool:
        return True

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str:
        payload = {
            "model": self._model,
            "input": [{"role": m.role, "content": m.content} for m in messages],
            "store": False,
        }
        try:
            resp = self._client.post("/responses", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("xai request timed out") from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(f"xai unreachable: {type(exc).__name__}") from exc
        if resp.status_code in (401, 403):
            raise ProviderUnavailableError(
                "xai authentication failed",
                public_message="xAI rejected the credentials. Check XAI_API_KEY.",
            )
        if resp.status_code == 404:
            raise ProviderUnavailableError(
                "xai model or endpoint not found",
                public_message=f"xAI did not accept model '{self._model}'. Check XAI_MODEL.",
            )
        if resp.status_code == 429:
            raise ProviderUnavailableError(
                "xai rate limited", public_message="xAI rate limit reached; retry later."
            )
        if resp.status_code >= 400:
            raise ProviderUnavailableError(f"xai returned HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderResponseError("xai returned non-JSON") from exc
        return extract_output_text(data)

    def health(self) -> ProviderHealth:
        # No request is made: a health probe must not send data or spend credits.
        return ProviderHealth(True, f"xAI configured (model {self._model}); not probed")


def extract_output_text(data: Any) -> str:
    """Concatenate ``output_text`` parts from ``message`` items of a Responses payload."""
    if not isinstance(data, dict) or not isinstance(data.get("output"), list):
        raise ProviderResponseError("unexpected xai response shape")
    parts: list[str] = []
    for item in data["output"]:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                text = content.get("text")
                if isinstance(text, str):
                    parts.append(text)
    if not parts:
        raise ProviderResponseError("xai response contained no output_text")
    return "".join(parts)
