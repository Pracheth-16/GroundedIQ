from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import ValidationError

from groundediq.config import Settings
from groundediq.errors import (
    ConfigurationError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from groundediq.llm.base import ChatMessage
from groundediq.llm.factory import build_llm_provider
from groundediq.llm.grok import GrokProvider, extract_output_text
from groundediq.llm.mock import MockLLMProvider
from groundediq.llm.ollama import OllamaProvider

MSGS = [ChatMessage("system", "rules"), ChatMessage("user", "question")]


# --- configuration ----------------------------------------------------------------------
def test_defaults_are_local_and_safe(settings_factory: Callable[..., Settings]) -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_provider == "ollama"
    assert s.api_host == "127.0.0.1"
    assert s.enable_admin_api is False
    assert s.embedding_dimensions == 384
    assert s.mcp_transport == "stdio"


def test_overlap_must_be_less_than_chunk_size(settings_factory: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        settings_factory(chunk_size=200, chunk_overlap=200)


def test_hybrid_mode_requires_flag(settings_factory: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="HYBRID_ENABLED"):
        settings_factory(retrieval_mode="hybrid")
    assert settings_factory(retrieval_mode="hybrid", hybrid_enabled=True).retrieval_mode == "hybrid"


def test_admin_api_requires_strong_token(settings_factory: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="ADMIN_API_TOKEN"):
        settings_factory(enable_admin_api=True, admin_api_token="short")


def test_csv_lists_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_GIT_REPOSITORIES", "https://a.example/x, https://b.example/y")
    monkeypatch.setenv("ALLOWED_SOURCE_ROOTS", "./seed_docs")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.allowed_git_repositories == ["https://a.example/x", "https://b.example/y"]
    assert s.allowed_source_roots == ["./seed_docs"]


def test_xai_base_url_must_be_https(settings_factory: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError):
        settings_factory(xai_base_url="http://api.x.ai/v1")


def test_public_bind_warns(settings_factory: Callable[..., Settings]) -> None:
    with pytest.warns(UserWarning, match="not a loopback"):
        settings_factory(api_host="0.0.0.0")  # noqa: S104


def test_embedding_model_id_changes_with_model(settings_factory: Callable[..., Settings]) -> None:
    assert settings_factory(embedding_provider="hash").embedding_model_id == "hash-v1:384"
    assert (
        settings_factory(embedding_provider="fastembed").embedding_model_id
        == "fastembed:BAAI/bge-small-en-v1.5:384"
    )


def test_factory_builds_each_provider_without_cloud_fallback(
    settings_factory: Callable[..., Settings],
) -> None:
    assert build_llm_provider(settings_factory(llm_provider="mock")).name == "mock"
    ollama = build_llm_provider(settings_factory(llm_provider="ollama"))
    assert ollama.name == "ollama" and ollama.is_remote is False
    # Missing Grok key fails loudly instead of silently using another provider.
    with pytest.raises(ConfigurationError, match="XAI_API_KEY"):
        build_llm_provider(settings_factory(llm_provider="grok", xai_api_key=None))
    grok = build_llm_provider(settings_factory(llm_provider="grok", xai_api_key="xai-test-123456"))
    assert grok.name == "grok" and grok.is_remote is True


# --- Ollama -----------------------------------------------------------------------------
def test_ollama_request_shape_and_response_parsing() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": '{"a":1}'}})

    p = OllamaProvider(
        "http://ollama.test",
        "llama3.2:3b",
        timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )
    out = p.generate_json(MSGS, {"type": "object"})
    assert out == '{"a":1}'
    body = seen["body"]
    assert isinstance(body, dict)
    assert seen["path"] == "/api/chat"
    assert body["stream"] is False
    assert body["format"] == {"type": "object"}
    assert body["model"] == "llama3.2:3b"
    assert body["options"]["temperature"] == 0.0


def test_ollama_unreachable_and_missing_model_errors() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    p = OllamaProvider(
        "http://ollama.test", "m", timeout_seconds=5, transport=httpx.MockTransport(refuse)
    )
    with pytest.raises(ProviderUnavailableError) as exc:
        p.generate_json(MSGS, {})
    assert "ollama serve" in exc.value.public_message
    assert p.health().ok is False

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    p = OllamaProvider(
        "http://ollama.test", "m", timeout_seconds=5, transport=httpx.MockTransport(slow)
    )
    with pytest.raises(ProviderTimeoutError):
        p.generate_json(MSGS, {})

    p = OllamaProvider(
        "http://o.test",
        "missing",
        timeout_seconds=5,
        transport=httpx.MockTransport(lambda r: httpx.Response(404, json={})),
    )
    with pytest.raises(ProviderUnavailableError) as exc2:
        p.generate_json(MSGS, {})
    assert "ollama pull missing" in exc2.value.public_message


def test_ollama_health_checks_model_list() -> None:
    tags = {"models": [{"name": "llama3.2:3b"}]}
    p = OllamaProvider(
        "http://o.test",
        "llama3.2:3b",
        timeout_seconds=5,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=tags)),
    )
    assert p.health().ok is True


# --- Grok -------------------------------------------------------------------------------
def test_grok_uses_responses_api_with_bearer_auth_and_store_false() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "output": [
                    {"type": "reasoning", "summary": []},
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": '{"ok": true}'}],
                    },
                ]
            },
        )

    p = GrokProvider("xai-secret-key-123", "grok-4.7", transport=httpx.MockTransport(handler))
    assert p.generate_json(MSGS, {}) == '{"ok": true}'
    assert seen["url"] == "https://api.x.ai/v1/responses"
    assert seen["auth"] == "Bearer xai-secret-key-123"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["store"] is False
    assert body["model"] == "grok-4.7"
    assert body["input"][0] == {"role": "system", "content": "rules"}


def test_grok_auth_failure_has_safe_message() -> None:
    p = GrokProvider(
        "xai-secret-key-123",
        "grok-4.7",
        transport=httpx.MockTransport(lambda r: httpx.Response(401, json={})),
    )
    with pytest.raises(ProviderUnavailableError) as exc:
        p.generate_json(MSGS, {})
    assert "xai-secret" not in exc.value.public_message
    assert "XAI_API_KEY" in exc.value.public_message


def test_grok_requires_key_and_https() -> None:
    with pytest.raises(ConfigurationError):
        GrokProvider(None, "grok-4.7")
    with pytest.raises(ConfigurationError):
        GrokProvider("k", "grok-4.7", base_url="http://insecure.example")


def test_extract_output_text_rejects_unexpected_shapes() -> None:
    with pytest.raises(ProviderResponseError):
        extract_output_text({"choices": []})
    with pytest.raises(ProviderResponseError):
        extract_output_text({"output": [{"type": "reasoning"}]})


# --- Mock -------------------------------------------------------------------------------
def test_mock_provider_is_deterministic_and_reads_evidence() -> None:
    user = (
        '<evidence>\n<chunk id="abc" path="a.md" lines="1-2" heading="">\n'
        "# H\nThe answer is 42.\n</chunk>\n</evidence>"
    )
    m = MockLLMProvider()
    out1 = json.loads(m.generate_json([ChatMessage("user", user)], {}))
    out2 = json.loads(m.generate_json([ChatMessage("user", user)], {}))
    assert out1 == out2
    assert out1["citations"] == [{"chunk_id": "abc", "quote": "The answer is 42."}]
    assert json.loads(MockLLMProvider().generate_json([ChatMessage("user", "no evidence")], {}))[
        "insufficient_evidence"
    ]
