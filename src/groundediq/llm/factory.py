"""Construct LLM providers. There is deliberately no automatic fallback: if the selected
provider fails, the request fails; a hosted provider is never used unless it was selected
explicitly (per request) or configured as the default."""

from __future__ import annotations

from groundediq.config import Settings
from groundediq.llm.base import LLMProvider
from groundediq.llm.grok import GrokProvider
from groundediq.llm.mock import MockLLMProvider
from groundediq.llm.ollama import OllamaProvider


def build_named_provider(name: str, settings: Settings) -> LLMProvider:
    """Build one provider by name. Raises ConfigurationError if it cannot be built."""
    if name == "mock":
        return MockLLMProvider()
    if name == "grok":
        key = settings.xai_api_key.get_secret_value() if settings.xai_api_key else None
        return GrokProvider(
            key,
            settings.xai_model,
            base_url=settings.xai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if name == "ollama":
        return OllamaProvider(
            settings.ollama_base_url,
            settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    raise ValueError(f"unknown LLM provider {name!r}")


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Build the configured *default* provider (DEFAULT_LLM_PROVIDER / legacy LLM_PROVIDER)."""
    return build_named_provider(settings.effective_default_llm_provider, settings)
