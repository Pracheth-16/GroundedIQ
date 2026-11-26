"""Per-request LLM provider selection.

The registry builds each provider at most once and hands out the *same immutable instance*
to every request that selects it. Selecting a provider never mutates shared state, so
concurrent requests using different providers cannot affect each other. There is no
fallback: an unconfigured or failing provider produces a typed error.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal

from groundediq.config import Settings
from groundediq.errors import ProviderNotConfiguredError
from groundediq.llm.base import LLMProvider
from groundediq.llm.factory import build_named_provider

SelectableProvider = Literal["ollama", "grok"]
SELECTABLE_PROVIDERS: tuple[SelectableProvider, ...] = ("ollama", "grok")


@dataclass(frozen=True)
class ProviderDescription:
    name: str
    model: str
    configured: bool
    is_remote: bool
    is_default: bool
    selectable: bool


class ProviderRegistry:
    def __init__(
        self,
        settings: Settings,
        *,
        default: LLMProvider | None = None,
        overrides: dict[str, LLMProvider] | None = None,
    ) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._built: dict[str, LLMProvider] = dict(overrides or {})
        self.default_name: str = settings.effective_default_llm_provider
        if default is not None:
            self._built[self.default_name] = default

    def _configured(self, name: str) -> bool:
        if name in self._built:
            return True
        if name == "grok":
            return self._settings.grok_configured
        if name == "ollama":
            return True
        # mock may only be used as the configured default (tests/development).
        return name == "mock" and name == self.default_name

    def get(self, name: str | None) -> LLMProvider:
        """Return the provider for ``name`` (None = default). Never substitutes another."""
        target = name or self.default_name
        if name is not None and name not in SELECTABLE_PROVIDERS and name != self.default_name:
            raise ProviderNotConfiguredError(
                f"provider {name!r} is not selectable", details={"provider": name}
            )
        with self._lock:
            provider = self._built.get(target)
            if provider is not None:
                return provider
            if not self._configured(target):
                message = (
                    "Grok is not configured on this server (XAI_API_KEY is missing)."
                    if target == "grok"
                    else f"The LLM provider '{target}' is not configured on this server."
                )
                raise ProviderNotConfiguredError(
                    f"{target} not configured",
                    public_message=message,
                    details={"provider": target},
                )
            provider = build_named_provider(target, self._settings)
            self._built[target] = provider
            return provider

    @property
    def default(self) -> LLMProvider:
        return self.get(None)

    def describe(self) -> list[ProviderDescription]:
        names: list[str] = list(SELECTABLE_PROVIDERS)
        if self.default_name not in names:
            names.append(self.default_name)
        out: list[ProviderDescription] = []
        for name in names:
            configured = self._configured(name)
            built = self._built.get(name)
            out.append(
                ProviderDescription(
                    name=name,
                    model=built.model if built else self._settings.llm_model_for(name),
                    configured=configured,
                    is_remote=built.is_remote if built else name == "grok",
                    is_default=name == self.default_name,
                    selectable=name in SELECTABLE_PROVIDERS,
                )
            )
        return out
