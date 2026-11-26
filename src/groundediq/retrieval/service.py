"""Semantic (pgvector) and experimental hybrid (vector + full-text, RRF) retrieval.

Score semantics
---------------
* ``similarity`` is always **cosine similarity** = ``1 - cosine_distance`` where
  ``cosine_distance`` is pgvector's ``<=>`` operator. Range [-1, 1]; higher is closer.
  This is the value compared with ``RETRIEVAL_MIN_SCORE`` for abstention, in both modes.
* ``score`` is the ranking score of the active mode: equal to ``similarity`` in semantic
  mode, and the Reciprocal Rank Fusion score ``sum(1 / (RRF_K + rank_i))`` in hybrid
  mode. RRF combines *ranks*, so raw cosine and ``ts_rank_cd`` values (which live on
  incompatible scales) are never added together.

Visibility and scoping
----------------------
Only chunks of document versions linked to an *enabled* source's *published* revision are
searchable. A ``source_id`` filter is part of the same SQL predicate, so it is applied by
the database while scanning the index - before ranking and LIMIT - not afterwards.
Filtered HNSW scans use pgvector >= 0.8 iterative index scans so a small source inside a
large index still returns its k nearest chunks (without them an approximate scan can
return fewer rows, even zero). Older pgvector is refused rather than silently degraded.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

from sqlalchemy import ColumnElement, Select, func, select, text
from sqlalchemy.orm import Session, defer, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import Chunk, Document, IndexJob, IndexRevision, RevisionDocument, Source
from groundediq.db.session import session_scope
from groundediq.embeddings.base import EmbeddingProvider
from groundediq.errors import (
    EmbeddingModelMismatchError,
    InvalidRequestError,
    PgvectorVersionError,
    SourceNotFoundError,
    SourceNotReadyError,
)

RetrievalMode = Literal["semantic", "hybrid"]
# (chunk, path, title, source name, similarity, logical document id)
_Row = tuple[Chunk, str, str | None, str, float, uuid.UUID]
MIN_PGVECTOR = (0, 8, 0)


def _row(r: Any) -> _Row:
    return (r[0], str(r[1]), r[2], str(r[3]), float(r[4]), r[5])


def parse_version(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in value.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def pgvector_version(session: Session) -> str | None:
    value = session.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).scalar_one_or_none()
    return str(value) if value is not None else None


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    chunk_id: str
    document_id: str
    source_id: str
    source_name: str
    path: str
    title: str | None
    heading_context: str | None
    start_line: int
    end_line: int
    text: str
    similarity: float
    score: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SearchResult:
    query: str
    mode: RetrievalMode
    embedding_model: str
    results: list[RetrievedChunk]
    source_id: str | None = None
    index_commit_sha: str | None = None

    @property
    def top_similarity(self) -> float | None:
        return max((r.similarity for r in self.results), default=None)


def published_document_ids(source_id: uuid.UUID | None = None) -> Select[Any]:
    """Document versions visible to readers: linked to an enabled source's published revision."""
    stmt = (
        select(RevisionDocument.document_id)
        .join(Source, Source.published_revision_id == RevisionDocument.revision_id)
        .where(Source.enabled.is_(True))
    )
    if source_id is not None:
        stmt = stmt.where(Source.id == source_id)
    return stmt


def source_query_state(session: Session, source_id: uuid.UUID) -> tuple[Source, str]:
    """Return the source and its query state: ready | disabled | pending |
    validation_failed | indexing | never_indexed."""
    source = session.get(Source, source_id)
    if source is None:
        raise SourceNotFoundError(f"source {source_id} not found")
    if not source.enabled:
        return source, "disabled"
    if source.validation_state == "pending":
        return source, "pending"
    if source.validation_state in ("denied", "invalid"):
        return source, "validation_failed"
    if source.published_revision_id is None:
        active = session.scalar(
            select(IndexJob.id)
            .where(IndexJob.source_id == source_id, IndexJob.status.in_(("queued", "running")))
            .limit(1)
        )
        return source, "indexing" if active else "never_indexed"
    return source, "ready"


_STATE_MESSAGES = {
    "disabled": "The source is disabled.",
    "pending": "The source is still being validated.",
    "validation_failed": "The source failed validation or was denied by policy.",
    "indexing": "The source is being indexed for the first time; try again when it finishes.",
    "never_indexed": "The source has not been indexed successfully yet.",
}


def require_queryable_source(session: Session, source_id: uuid.UUID) -> tuple[Source, str | None]:
    """Raise a typed error unless the source has a published revision to serve.

    A source whose *latest* job failed but which still has a published revision is
    queryable: readers keep using the last known-good index.
    """
    source, state = source_query_state(session, source_id)
    if state != "ready":
        raise SourceNotReadyError(
            f"source {source_id} not ready: {state}",
            public_message=_STATE_MESSAGES[state],
            details={"source_id": str(source_id), "state": state},
        )
    revision = session.get(IndexRevision, source.published_revision_id)
    return source, revision.commit_sha if revision else None


class RetrievalService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedder: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._factory = session_factory
        self._embedder = embedder
        self._settings = settings
        self._pgvector_ok = False
        self._pgvector_lock = threading.Lock()

    # -- validation -------------------------------------------------------------------
    def validate(
        self, query: str, top_k: int | None, mode: str | None
    ) -> tuple[str, int, RetrievalMode]:
        q = (query or "").strip()
        if not q:
            raise InvalidRequestError("empty query", public_message="Query must not be empty.")
        if len(q) > self._settings.max_query_chars:
            raise InvalidRequestError(
                "query too long",
                public_message=f"Query exceeds {self._settings.max_query_chars} characters.",
            )
        k = self._settings.retrieval_top_k if top_k is None else top_k
        if not 1 <= k <= self._settings.retrieval_max_top_k:
            raise InvalidRequestError(
                "top_k out of range",
                public_message=f"top_k must be between 1 and {self._settings.retrieval_max_top_k}.",
            )
        m = mode or self._settings.retrieval_mode
        if m not in ("semantic", "hybrid"):
            raise InvalidRequestError("bad mode", public_message="Unsupported retrieval mode.")
        if m == "hybrid" and not self._settings.hybrid_enabled:
            raise InvalidRequestError(
                "hybrid disabled",
                public_message="Hybrid retrieval is disabled (HYBRID_ENABLED=false).",
            )
        return q, k, m  # type: ignore[return-value]

    def ensure_pgvector(self, session: Session) -> None:
        if self._pgvector_ok:
            return
        with self._pgvector_lock:
            version = pgvector_version(session)
            if version is None or parse_version(version) < MIN_PGVECTOR:
                raise PgvectorVersionError(
                    f"pgvector {version!r} < 0.8.0",
                    details={"installed": version, "required": "0.8.0"},
                )
            self._pgvector_ok = True

    # -- public API -------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        source_id: uuid.UUID | None = None,
        mode: str | None = None,
    ) -> SearchResult:
        q, k, m = self.validate(query, top_k, mode)
        model_id = self._embedder.model_id
        scope = str(source_id) if source_id is not None else None
        commit: str | None = None
        with session_scope(self._factory) as session:
            self.ensure_pgvector(session)
            if source_id is not None:
                _source, commit = require_queryable_source(session, source_id)
            if not self._has_compatible_chunks(session, model_id):
                return SearchResult(
                    query=q,
                    mode=m,
                    embedding_model=model_id,
                    results=[],
                    source_id=scope,
                    index_commit_sha=commit,
                )
        query_vec = self._embedder.embed_query(q)
        with session_scope(self._factory) as session:
            # Iterative scans keep filtered (scoped / published-only) HNSW searches exact
            # in the number of rows returned; ef_search bounds each scan step.
            session.execute(select(func.set_config("hnsw.ef_search", str(max(100, k * 4)), True)))
            session.execute(
                select(
                    func.set_config("hnsw.iterative_scan", self._settings.hnsw_iterative_scan, True)
                )
            )
            if m == "semantic":
                rows = self._semantic(session, query_vec, model_id, source_id, k)
                results = [self._to_result(i + 1, row, row[4]) for i, row in enumerate(rows)]
            else:
                results = self._hybrid(session, q, query_vec, model_id, source_id, k)
        return SearchResult(
            query=q,
            mode=m,
            embedding_model=model_id,
            results=results,
            source_id=scope,
            index_commit_sha=commit,
        )

    # -- internals ----------------------------------------------------------------------
    def _has_compatible_chunks(self, session: Session, model_id: str) -> bool:
        if session.scalar(select(Chunk.id).where(Chunk.embedding_model == model_id).limit(1)):
            return True
        other = session.scalar(select(Chunk.embedding_model).limit(1))
        if other is not None:
            raise EmbeddingModelMismatchError(
                f"index built with {other!r}, configured provider is {model_id!r}"
            )
        return False  # genuinely empty index

    def _base(
        self, similarity_expr: ColumnElement[Any], source_id: uuid.UUID | None
    ) -> Select[Any]:
        return (
            select(
                Chunk,
                Document.relative_path,
                Document.title,
                Source.name,
                similarity_expr,
                Document.logical_id,
            )
            .join(Document, Chunk.document_id == Document.id)
            .join(Source, Chunk.source_id == Source.id)
            .where(Chunk.document_id.in_(published_document_ids(source_id)))
            .options(defer(Chunk.embedding), defer(Chunk.search_tsv))
        )

    def _semantic(
        self,
        session: Session,
        query_vec: list[float],
        model_id: str,
        source_id: uuid.UUID | None,
        limit: int,
    ) -> list[_Row]:
        distance = Chunk.embedding.cosine_distance(query_vec)
        stmt = (
            self._base((1 - distance).label("similarity"), source_id)
            .where(Chunk.embedding_model == model_id)
            .order_by(distance)
            .limit(limit)
        )
        if source_id is not None:
            stmt = stmt.where(Chunk.source_id == source_id)
        return [_row(r) for r in session.execute(stmt).all()]

    def _hybrid(
        self,
        session: Session,
        query: str,
        query_vec: list[float],
        model_id: str,
        source_id: uuid.UUID | None,
        k: int,
    ) -> list[RetrievedChunk]:
        n = max(self._settings.hybrid_candidates, k)
        semantic = self._semantic(session, query_vec, model_id, source_id, n)

        tsq = func.websearch_to_tsquery("english", query)
        lex_rank = func.ts_rank_cd(Chunk.search_tsv, tsq)
        similarity = (1 - Chunk.embedding.cosine_distance(query_vec)).label("similarity")
        lex_stmt = (
            self._base(similarity, source_id)
            .where(Chunk.embedding_model == model_id, Chunk.search_tsv.op("@@")(tsq))
            .order_by(lex_rank.desc(), Chunk.id)
            .limit(n)
        )
        if source_id is not None:
            lex_stmt = lex_stmt.where(Chunk.source_id == source_id)
        lexical = [_row(r) for r in session.execute(lex_stmt).all()]

        rrf_k = self._settings.rrf_k
        fused: dict[uuid.UUID, float] = {}
        info: dict[uuid.UUID, _Row] = {}
        for ranked in (semantic, lexical):
            for rank, row in enumerate(ranked, start=1):
                chunk = row[0]
                fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)
                info[chunk.id] = row
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], str(kv[0])))[:k]
        return [self._to_result(i, info[cid], score) for i, (cid, score) in enumerate(ordered, 1)]

    @staticmethod
    def _to_result(rank: int, row: _Row, score: float) -> RetrievedChunk:
        chunk, path, title, source_name, similarity, logical_id = row
        return RetrievedChunk(
            rank=rank,
            chunk_id=str(chunk.id),
            document_id=str(logical_id),
            source_id=str(chunk.source_id),
            source_name=source_name,
            path=path,
            title=title,
            heading_context=chunk.heading_context,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            text=chunk.text,
            similarity=round(float(similarity), 6),
            score=round(float(score), 6),
        )
