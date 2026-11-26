"""Shared fake LLM provider for provider-selection tests."""

from __future__ import annotations

import json
import threading
from typing import Any

from groundediq.errors import ProviderTimeoutError, ProviderUnavailableError
from groundediq.llm.base import ChatMessage, ProviderHealth


class FakeProvider:
    def __init__(self, name: str, *, remote: bool = False) -> None:
        self.name = name
        self.model = f"{name}-model"
        self.is_remote = remote
        self.fail: str | None = None
        self.calls = 0
        self.successes = 0
        self._lock = threading.Lock()

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str:
        with self._lock:
            self.calls += 1
        if self.fail == "unavailable":
            raise ProviderUnavailableError(f"{self.name} down (internal detail)")
        if self.fail == "timeout":
            raise ProviderTimeoutError(f"{self.name} timeout")
        user = messages[-1].content
        chunk_id = user.split('<chunk id="', 1)[1].split('"', 1)[0]
        body = user.split(f'<chunk id="{chunk_id}"', 1)[1].split(">\n", 1)[1]
        quote = next(
            line.strip() for line in body.splitlines() if line.strip() and not line.startswith("#")
        )
        with self._lock:
            self.successes += 1
        return json.dumps(
            {
                "answer": f"answered by {self.name}",
                "insufficient_evidence": False,
                "citations": [{"chunk_id": chunk_id, "quote": quote}],
            }
        )

    def health(self) -> ProviderHealth:
        return ProviderHealth(True, "fake")
