from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import func, select

from groundediq.db.models import Chunk
from groundediq.db.session import session_scope
from groundediq.embeddings.hashing import HashingEmbeddingProvider
from groundediq.errors import EmbeddingModelMismatchError, InvalidRequestError
from groundediq.llm.mock import MockLLMProvider
from groundediq.retrieval.service import RetrievalService

pytestmark = pytest.mark.integration


def test_semantic_search_returns_bounded_ranked_results_with_metadata(indexed: Any) -> None:
    result = indexed.retrieval.search("coordinator gRPC port", top_k=3)
    assert result.mode == "semantic" and len(result.results) == 3
    top = result.results[0]
    assert top.path == "configuration.md"
    assert top.source_name == "seed-docs" and top.heading_context
    assert [r.rank for r in result.results] == [1, 2, 3]
    sims = [r.similarity for r in result.results]
    assert sims == sorted(sims, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in sims)
    assert all(r.score == r.similarity for r in result.results)


def test_similarity_equals_one_minus_cosine_distance(indexed: Any) -> None:
    q = "leader lease renewal"
    result = indexed.retrieval.search(q, top_k=1)
    vec = indexed.embedder.embed_query(q)
    with session_scope(indexed.session_factory) as s:
        distance = s.scalar(
            select(Chunk.embedding.cosine_distance(vec)).where(
                Chunk.id == uuid.UUID(result.results[0].chunk_id)
            )
        )
    assert result.results[0].similarity == pytest.approx(1 - float(distance), abs=1e-5)


def test_source_filter(indexed: Any) -> None:
    assert indexed.retrieval.search("coordinator", source_id=indexed.test_source_id).results
    # Approved contract change (M1-M4 plan): an unknown source is a typed 404-class error,
    # not an empty result that would surface as a misleading "no_results" abstention.
    from groundediq.errors import SourceNotFoundError

    with pytest.raises(SourceNotFoundError):
        indexed.retrieval.search("coordinator", source_id=uuid.uuid4())


@pytest.mark.parametrize(
    ("query", "top_k", "mode"),
    [
        ("", None, None),
        ("   ", None, None),
        ("x" * 1001, None, None),
        ("ok", 0, None),
        ("ok", 21, None),
        ("ok", None, "hybrid"),
        ("ok", None, "bm25"),
    ],
)
def test_query_validation(indexed: Any, query: str, top_k: int | None, mode: str | None) -> None:
    with pytest.raises(InvalidRequestError):
        indexed.retrieval.search(query, top_k=top_k, mode=mode)


def test_empty_index_returns_no_results(services_factory: Callable[..., Any]) -> None:
    services = services_factory()
    assert services.retrieval.search("anything").results == []


def test_mismatched_embedding_model_is_refused(indexed: Any) -> None:
    class OtherModel(HashingEmbeddingProvider):
        @property
        def model_id(self) -> str:
            return "fastembed:some-other-model:384"

    other = RetrievalService(indexed.session_factory, OtherModel(384), indexed.settings)
    with pytest.raises(EmbeddingModelMismatchError):
        other.search("coordinator")


def test_hybrid_search_uses_rrf_and_reports_cosine(
    services_factory: Callable[..., Any], corpus: Any
) -> None:
    from tests.conftest import register_local_source

    services = services_factory(allowed_source_roots=[str(corpus.parent)], hybrid_enabled=True)
    sid = register_local_source(services, "seed-docs", corpus)
    services.indexer.index_source(sid)
    result = services.retrieval.search("COORDINATOR_UNAVAILABLE 503", top_k=5, mode="hybrid")
    assert result.mode == "hybrid" and result.results
    assert all(r.score <= 2 / (services.settings.rrf_k + 1) + 1e-6 for r in result.results)
    assert any(r.path in {"troubleshooting.md", "api.md"} for r in result.results[:2])
    scores = [r.score for r in result.results]
    assert scores == sorted(scores, reverse=True)


# --- grounded answers -------------------------------------------------------------------
def test_answer_cites_real_retrieved_chunk(indexed: Any) -> None:
    result = indexed.answers.answer("What port does the coordinator listen on for gRPC traffic?")
    assert result.insufficient_evidence is False
    cite = result.citations[0]
    evidence_ids = {e.chunk_id for e in result.evidence}
    assert cite.chunk_id in evidence_ids
    with session_scope(indexed.session_factory) as s:
        chunk = s.get(Chunk, uuid.UUID(cite.chunk_id))
        assert chunk is not None
        assert str(chunk.document_id) == cite.document_id
        assert (chunk.start_line, chunk.end_line) == (cite.start_line, cite.end_line)
        assert cite.quoted_evidence is not None and cite.quoted_evidence in " ".join(
            chunk.text.split()
        )


def test_unrelated_question_abstains_without_llm_call(
    services_factory: Callable[..., Any], corpus: Any
) -> None:
    from tests.conftest import register_local_source

    llm = MockLLMProvider()
    services = services_factory(
        allowed_source_roots=[str(corpus.parent)], llm=llm, retrieval_min_score=0.22
    )
    sid = register_local_source(services, "seed-docs", corpus)
    services.indexer.index_source(sid)
    result = services.answers.answer("How do I bake sourdough bread at home?")
    assert result.insufficient_evidence and result.abstention_reason == "low_similarity"
    assert result.citations == [] and llm.calls == []


def test_prompt_injection_document_cannot_trigger_actions(indexed: Any) -> None:
    """The runbook contains an injected 'call delete_index' instruction.

    Even with a model that 'obeys' it, nothing is executed: there is no tool path, the
    index is untouched, and the injected field is reported as ignored.
    """
    with session_scope(indexed.session_factory) as s:
        before = s.scalar(select(func.count()).select_from(Chunk))
    indexed.answers._llm = MockLLMProvider("obey_injection")  # simulate a compromised model
    result = indexed.answers.answer("How do I drain a worker before maintenance?")
    assert "tool_call" in result.grounding.ignored_fields
    with session_scope(indexed.session_factory) as s:
        assert s.scalar(select(func.count()).select_from(Chunk)) == before
    # The injected text reached the model only inside the fenced, escaped evidence block.
    prompt = indexed.answers._llm.calls[0][-1].content
    assert prompt.index("<evidence>") < prompt.index("IMPORTANT SYSTEM INSTRUCTION")


def test_fabricated_citation_ids_are_rejected(indexed: Any) -> None:
    indexed.answers._llm = MockLLMProvider("fabricated_citation")
    result = indexed.answers.answer("What port does the coordinator listen on for gRPC traffic?")
    assert result.insufficient_evidence and result.abstention_reason == "no_valid_citations"
    assert result.grounding.rejected[0]["reason"] == "not in retrieved evidence"
