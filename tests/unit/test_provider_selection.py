"""Runtime LLM provider selection: defaults, compatibility, no fallback, isolation."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from pydantic import ValidationError

from groundediq.config import Settings
from groundediq.errors import ProviderNotConfiguredError, ProviderUnavailableError
from groundediq.generation.service import AnswerService
from groundediq.llm.base import ChatMessage, ProviderHealth
from groundediq.llm.registry import ProviderRegistry
from groundediq.retrieval.service import RetrievedChunk, SearchResult


class FakeProvider:
    def __init__(self, name: str, *, fail: bool = False, remote: bool = False) -> None:
        self.name = name
        self.model = f"{name}-model"
        self.is_remote = remote
        self.fail = fail
        self.calls = 0
        self._lock = threading.Lock()

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str:
        with self._lock:
            self.calls += 1
        if self.fail:
            raise ProviderUnavailableError(f"{self.name} down")
        chunk_id = messages[-1].content.split('<chunk id="', 1)[1].split('"', 1)[0]
        return json.dumps(
            {
                "answer": f"answered by {self.name}",
                "insufficient_evidence": False,
                "citations": [
                    {"chunk_id": chunk_id, "quote": "The coordinator listens on port 7400."}
                ],
            }
        )

    def health(self) -> ProviderHealth:
        return ProviderHealth(True, "ok")


# --- configuration -------------------------------------------------------------------------
def test_default_provider_is_ollama(settings_factory: Callable[..., Settings]) -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.effective_default_llm_provider == "ollama"
    assert s.llm_provider == "ollama"  # legacy attribute remains meaningful


def test_default_llm_provider_wins_and_mirrors_legacy_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "grok")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.effective_default_llm_provider == "grok"
    assert s.llm_provider == "grok"
    assert s.uses_legacy_llm_provider is False


def test_legacy_llm_provider_still_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.effective_default_llm_provider == "grok"
    assert s.uses_legacy_llm_provider is True


def test_conflicting_legacy_and_new_settings_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    with pytest.raises(ValidationError, match="disagree"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_mock_cannot_be_production_default(settings_factory: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="mock"):
        settings_factory(app_env="production", llm_provider="mock")


# --- registry ----------------------------------------------------------------------------
def test_registry_selects_explicit_providers_without_fallback(
    settings_factory: Callable[..., Settings],
) -> None:
    s = settings_factory(llm_provider="ollama", xai_api_key=None)
    reg = ProviderRegistry(s)
    assert reg.get(None).name == "ollama"
    assert reg.get("ollama") is reg.get(None)  # built once, shared, immutable
    with pytest.raises(ProviderNotConfiguredError) as exc:
        reg.get("grok")
    assert exc.value.details == {"provider": "grok"}
    assert "XAI_API_KEY" in exc.value.public_message
    with pytest.raises(ProviderNotConfiguredError):
        reg.get("mock")  # mock is never selectable per request


def test_registry_builds_grok_when_key_present(settings_factory: Callable[..., Settings]) -> None:
    reg = ProviderRegistry(settings_factory(llm_provider="ollama", xai_api_key="xai-unit-test-key"))
    grok = reg.get("grok")
    assert grok.name == "grok" and grok.is_remote is True
    described = {d.name: d for d in reg.describe()}
    assert described["grok"].configured is True and described["ollama"].is_default is True
    assert "xai-unit-test-key" not in repr(reg.describe())


def test_describe_reports_unconfigured_grok(settings_factory: Callable[..., Settings]) -> None:
    described = {
        d.name: d for d in ProviderRegistry(settings_factory(llm_provider="ollama")).describe()
    }
    assert described["grok"].configured is False
    assert described["grok"].selectable is True


# --- answer service with per-call providers ------------------------------------------------
CID = str(uuid.uuid4())


def _search(source_id: str | None = None) -> SearchResult:
    chunk = RetrievedChunk(
        rank=1, chunk_id=CID, document_id=str(uuid.uuid4()),
        source_id=source_id or str(uuid.uuid4()),
        source_name="s", path="c.md", title=None, heading_context=None, start_line=1, end_line=2,
        text="The coordinator listens on port 7400.", similarity=0.9, score=0.9,
    )  # fmt: skip
    return SearchResult(
        query="q", mode="semantic", embedding_model="m", results=[chunk], source_id=source_id
    )


def test_per_call_provider_is_used_and_reported(settings_factory: Callable[..., Settings]) -> None:
    default, other = FakeProvider("ollama"), FakeProvider("grok", remote=True)
    svc = AnswerService(retrieval=None, llm=default, settings=settings_factory())  # type: ignore[arg-type]
    result = svc.answer_from_search(_search(), llm=other, requested_provider="grok")
    assert (result.provider, result.model, result.requested_provider) == (
        "grok",
        "grok-model",
        "grok",
    )
    assert result.llm_called is True and other.calls == 1 and default.calls == 0


def test_failing_selected_provider_never_falls_back(
    settings_factory: Callable[..., Settings],
) -> None:
    default, broken = FakeProvider("ollama"), FakeProvider("grok", fail=True)
    svc = AnswerService(retrieval=None, llm=default, settings=settings_factory())  # type: ignore[arg-type]
    with pytest.raises(ProviderUnavailableError):
        svc.answer_from_search(_search(), llm=broken, requested_provider="grok")
    assert default.calls == 0


def test_abstention_before_generation_reports_llm_not_called(
    settings_factory: Callable[..., Settings],
) -> None:
    grok = FakeProvider("grok", remote=True)
    svc = AnswerService(
        retrieval=None, llm=grok, settings=settings_factory(retrieval_min_score=0.99)
    )  # type: ignore[arg-type]
    result = svc.answer_from_search(_search(), llm=grok)
    assert result.insufficient_evidence and result.llm_called is False and grok.calls == 0


def test_concurrent_requests_with_different_providers_are_isolated(
    settings_factory: Callable[..., Settings],
) -> None:
    a, b = FakeProvider("ollama"), FakeProvider("grok", remote=True)
    svc = AnswerService(retrieval=None, llm=a, settings=settings_factory())  # type: ignore[arg-type]

    def run(i: int) -> str:
        provider = a if i % 2 == 0 else b
        result = svc.answer_from_search(_search(), llm=provider)
        assert result.answer == f"answered by {provider.name}"
        return result.provider

    with ThreadPoolExecutor(max_workers=8) as pool:
        names = list(pool.map(run, range(40)))
    assert names.count("ollama") == 20 and names.count("grok") == 20
    assert a.calls == 20 and b.calls == 20


def test_scoped_answers_reject_citations_outside_the_source(
    settings_factory: Callable[..., Settings],
) -> None:
    source = str(uuid.uuid4())
    search = _search(source)
    foreign = RetrievedChunk(
        **{
            **search.results[0].as_dict(),
            "source_id": str(uuid.uuid4()),
            "chunk_id": str(uuid.uuid4()),
        }
    )  # type: ignore[arg-type]
    scoped = SearchResult(
        query="q",
        mode="semantic",
        embedding_model="m",
        results=[foreign, *search.results],
        source_id=source,
    )
    svc = AnswerService(retrieval=None, llm=FakeProvider("ollama"), settings=settings_factory())  # type: ignore[arg-type]
    result = svc.answer_from_search(scoped)
    # The foreign chunk is dropped before generation; only in-scope evidence is cited.
    assert all(c.source_id == source for c in result.citations)
    assert all(e.source_id == source for e in result.evidence)
