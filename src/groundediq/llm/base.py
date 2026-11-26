"""LLM provider interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ProviderHealth:
    ok: bool
    detail: str


class LLMProvider(Protocol):
    """Generates a JSON string answer. Providers never execute tools or actions."""

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def is_remote(self) -> bool:
        """True if prompts (including retrieved evidence) leave this machine."""
        ...

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str: ...

    def health(self) -> ProviderHealth: ...
