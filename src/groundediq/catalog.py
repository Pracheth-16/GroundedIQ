"""Read-only access to sources, published documents, chunks and jobs (API and MCP).

All content returned here comes from the database, never from client-supplied paths.
Documents are addressed by their stable *logical* ID (uuid5(source, path)) and resolved
within the source's currently published revision.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from groundediq.db.models import Chunk, Document, IndexJob, IndexRevision, RevisionDocument, Source
from groundediq.db.session import session_scope, vector_column_dimensions
from groundediq.errors import JobNotFoundError, NotFoundError, SourceNotFoundError
from groundediq.retrieval.service import source_query_state


@dataclass(frozen=True)
class RevisionInfo:
    id: str
    commit_sha: str | None
    published_at: datetime | None
    document_count: int
    chunk_count: int


@dataclass(frozen=True)
class JobInfo:
    id: str
    source_id: str
    status: str
    phase: str | None
    progress: dict[str, Any]
    attempt: int
    max_attempts: int
    cancel_requested: bool
    requested_ref: str | None
    resolved_commit_sha: str | None
    error_category: str | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


@dataclass(frozen=True)
class SourceInfo:
    id: str
    name: str
    source_type: str
    location: str
    git_ref: str | None
    subdirectory: str | None
    enabled: bool
    last_indexed_at: datetime | None
    last_indexed_revision: str | None
    last_index_status: str | None
    document_count: int
    chunk_count: int
    origin: str = "config"
    repository: str | None = None
    repo_identity: str | None = None
    access_policy: str | None = None
    validation_state: str = "valid"
    validation_error_code: str | None = None
    query_state: str = "ready"
    published_revision: RevisionInfo | None = None
    latest_job: JobInfo | None = None


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    source_id: str
    path: str
    title: str | None
    headings: list[dict[str, object]]
    content_hash: str
    source_revision: str | None
    chunk_count: int
    size_bytes: int
    last_indexed_at: datetime


@dataclass(frozen=True)
class ChunkInfo:
    id: str
    document_id: str
    source_id: str
    chunk_index: int
    heading_context: str | None
    start_line: int
    end_line: int
    text: str
    embedding_model: str


@dataclass(frozen=True)
class DocumentDetail:
    source: SourceInfo
    document: DocumentInfo
    chunks: list[ChunkInfo]
    truncated: bool


@dataclass(frozen=True)
class ChunkDetail:
    source: SourceInfo
    document: DocumentInfo
    chunk: ChunkInfo


@dataclass(frozen=True)
class IndexStatus:
    vector_dimensions: int | None
    chunks_by_model: dict[str, int]
    documents: int
    sources: int


def job_info(job: IndexJob) -> JobInfo:
    return JobInfo(
        id=str(job.id),
        source_id=str(job.source_id),
        status=job.status,
        phase=job.phase,
        progress=dict(job.progress or {}),
        attempt=job.attempt,
        max_attempts=job.max_attempts,
        cancel_requested=job.cancel_requested,
        requested_ref=job.requested_ref,
        resolved_commit_sha=job.resolved_commit_sha,
        error_category=job.error_category,
        error_code=job.error_code,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def _doc_info(d: Document) -> DocumentInfo:
    return DocumentInfo(
        id=str(d.logical_id),
        source_id=str(d.source_id),
        path=d.relative_path,
        title=d.title,
        headings=list(d.headings or []),
        content_hash=d.content_hash,
        source_revision=d.source_revision,
        chunk_count=d.chunk_count,
        size_bytes=d.size_bytes,
        last_indexed_at=d.last_indexed_at,
    )


def _chunk_info(c: Chunk, logical_id: uuid.UUID) -> ChunkInfo:
    return ChunkInfo(
        id=str(c.id),
        document_id=str(logical_id),
        source_id=str(c.source_id),
        chunk_index=c.chunk_index,
        heading_context=c.heading_context,
        start_line=c.start_line,
        end_line=c.end_line,
        text=c.text,
        embedding_model=c.embedding_model,
    )


class CatalogService:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._factory = session_factory

    # -- sources --------------------------------------------------------------------
    def _source_info(self, session: Session, source: Source) -> SourceInfo:
        docs = chunks = 0
        revision: RevisionInfo | None = None
        if source.published_revision_id is not None:
            rev = session.get(IndexRevision, source.published_revision_id)
            docs = int(
                session.scalar(
                    select(func.count())
                    .select_from(RevisionDocument)
                    .where(RevisionDocument.revision_id == source.published_revision_id)
                )
                or 0
            )
            chunks = int(
                session.scalar(
                    select(func.count())
                    .select_from(Chunk)
                    .join(RevisionDocument, RevisionDocument.document_id == Chunk.document_id)
                    .where(RevisionDocument.revision_id == source.published_revision_id)
                )
                or 0
            )
            if rev is not None:
                revision = RevisionInfo(
                    id=str(rev.id),
                    commit_sha=rev.commit_sha,
                    published_at=rev.published_at,
                    document_count=docs,
                    chunk_count=chunks,
                )
        latest = session.scalars(
            select(IndexJob)
            .where(IndexJob.source_id == source.id)
            .order_by(IndexJob.created_at.desc())
            .limit(1)
        ).first()
        _src, state = source_query_state(session, source.id)
        return SourceInfo(
            id=str(source.id),
            name=source.name,
            source_type=source.source_type,
            location=source.location,
            git_ref=source.git_ref,
            subdirectory=source.subdirectory,
            enabled=source.enabled,
            last_indexed_at=source.last_indexed_at,
            last_indexed_revision=source.last_indexed_revision,
            last_index_status=source.last_index_status,
            document_count=docs,
            chunk_count=chunks,
            origin=source.origin,
            repository=source.repo_url,
            repo_identity=source.repo_identity,
            access_policy=source.access_policy,
            validation_state=source.validation_state,
            validation_error_code=source.validation_error_code,
            query_state=state,
            published_revision=revision,
            latest_job=job_info(latest) if latest else None,
        )

    def list_sources(self) -> list[SourceInfo]:
        with session_scope(self._factory) as session:
            return [
                self._source_info(session, s)
                for s in session.scalars(select(Source).order_by(Source.name))
            ]

    def get_source(self, source_id: uuid.UUID) -> SourceInfo:
        with session_scope(self._factory) as session:
            source = session.get(Source, source_id)
            if source is None:
                raise SourceNotFoundError("source not found")
            return self._source_info(session, source)

    # -- documents ------------------------------------------------------------------
    def list_documents(self, source_id: uuid.UUID) -> list[DocumentInfo]:
        with session_scope(self._factory) as session:
            source = session.get(Source, source_id)
            if source is None:
                raise SourceNotFoundError("source not found")
            if source.published_revision_id is None:
                return []
            docs = session.scalars(
                select(Document)
                .join(RevisionDocument, RevisionDocument.document_id == Document.id)
                .where(RevisionDocument.revision_id == source.published_revision_id)
                .order_by(Document.relative_path)
            )
            return [_doc_info(d) for d in docs]

    def _published_version(
        self, session: Session, logical_id: uuid.UUID, source_id: uuid.UUID | None
    ) -> Document | None:
        stmt = (
            select(Document)
            .join(RevisionDocument, RevisionDocument.document_id == Document.id)
            .join(Source, Source.published_revision_id == RevisionDocument.revision_id)
            .where(Document.logical_id == logical_id)
        )
        if source_id is not None:
            stmt = stmt.where(Source.id == source_id)
        return session.scalars(stmt).first()

    def get_document(
        self,
        document_id: uuid.UUID,
        *,
        source_id: uuid.UUID | None = None,
        max_chars: int = 50_000,
    ) -> DocumentDetail:
        with session_scope(self._factory) as session:
            doc = self._published_version(session, document_id, source_id)
            if doc is None:
                raise NotFoundError("document not found", public_message="Document not found.")
            source = self._source_info(session, doc.source)
            chunks: list[ChunkInfo] = []
            used = 0
            truncated = False
            rows = session.scalars(
                select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.chunk_index)
            )
            for c in rows:
                if used + len(c.text) > max_chars:
                    truncated = True
                    break
                used += len(c.text)
                chunks.append(_chunk_info(c, doc.logical_id))
            return DocumentDetail(
                source=source, document=_doc_info(doc), chunks=chunks, truncated=truncated
            )

    def get_chunk(self, chunk_id: uuid.UUID) -> ChunkDetail:
        """A chunk is visible only while its document version is in a published revision."""
        with session_scope(self._factory) as session:
            row = session.execute(
                select(Chunk, Document)
                .join(Document, Document.id == Chunk.document_id)
                .join(RevisionDocument, RevisionDocument.document_id == Document.id)
                .join(Source, Source.published_revision_id == RevisionDocument.revision_id)
                .where(Chunk.id == chunk_id)
            ).first()
            if row is None:
                raise NotFoundError("chunk not found", public_message="Chunk not found.")
            chunk, doc = row
            return ChunkDetail(
                source=self._source_info(session, doc.source),
                document=_doc_info(doc),
                chunk=_chunk_info(chunk, doc.logical_id),
            )

    # -- jobs -------------------------------------------------------------------------
    def get_job(self, job_id: uuid.UUID) -> JobInfo:
        with session_scope(self._factory) as session:
            job = session.get(IndexJob, job_id)
            if job is None:
                raise JobNotFoundError("job not found")
            return job_info(job)

    def list_jobs(self, source_id: uuid.UUID, limit: int = 20) -> list[JobInfo]:
        with session_scope(self._factory) as session:
            if session.get(Source, source_id) is None:
                raise SourceNotFoundError("source not found")
            jobs = session.scalars(
                select(IndexJob)
                .where(IndexJob.source_id == source_id)
                .order_by(IndexJob.created_at.desc())
                .limit(limit)
            )
            return [job_info(j) for j in jobs]

    # -- status ------------------------------------------------------------------------
    def index_status(self) -> IndexStatus:
        with session_scope(self._factory) as session:
            dims = vector_column_dimensions(session)
            by_model = {
                str(model): int(count)
                for model, count in session.execute(
                    select(Chunk.embedding_model, func.count()).group_by(Chunk.embedding_model)
                )
            }
            docs = session.scalar(
                select(func.count())
                .select_from(RevisionDocument)
                .join(Source, Source.published_revision_id == RevisionDocument.revision_id)
            )
            sources = session.scalar(select(func.count()).select_from(Source)) or 0
            return IndexStatus(
                vector_dimensions=dims,
                chunks_by_model=by_model,
                documents=int(docs or 0),
                sources=int(sources),
            )
