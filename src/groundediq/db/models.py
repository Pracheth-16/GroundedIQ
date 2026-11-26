"""SQLAlchemy ORM models.

Source -> IndexRevision -(revision_documents)-> Document (an immutable document *version*)
-> Chunk. A source serves exactly one *published* revision; a refresh builds a *staging*
revision and publishes it atomically by moving ``sources.published_revision_id``. Document
versions whose content and index configuration are unchanged are shared between revisions
(linked, not copied), so their chunk IDs and embeddings are reused.

The vector column is declared without a fixed dimension in the ORM; the Alembic
migration creates it as ``vector(EMBEDDING_DIMENSIONS)`` and the readiness check
verifies that the database dimension matches the configured embedding provider.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    # For local sources: the configured path relative to the working directory.
    # For git sources: the approved repository URL (never containing credentials).
    location: Mapped[str] = mapped_column(Text, nullable=False)
    # Requested ref (branch/tag/SHA); NULL means the repository's default branch.
    git_ref: Mapped[str | None] = mapped_column(String(255))
    subdirectory: Mapped[str | None] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_indexed_revision: Mapped[str | None] = mapped_column(String(64))
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_index_status: Mapped[str | None] = mapped_column(String(32))
    last_index_error: Mapped[str | None] = mapped_column(Text)
    # 'config' = sources.toml (operator); 'api' = registered through the HTTP API.
    origin: Mapped[str] = mapped_column(String(16), nullable=False, default="config")
    repo_identity: Mapped[str | None] = mapped_column(Text)  # e.g. github.com/owner/repo
    repo_url: Mapped[str | None] = mapped_column(Text)  # normalised https URL for display
    access_policy: Mapped[str | None] = mapped_column(String(16))  # allowlist | public
    validation_state: Mapped[str] = mapped_column(String(16), nullable=False, default="valid")
    validation_error_code: Mapped[str | None] = mapped_column(String(64))
    published_revision_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "index_revisions.id", ondelete="SET NULL", use_alter=True, name="fk_sources_published"
        ),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    documents: Mapped[list[Document]] = relationship(
        back_populates="source", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint("source_type IN ('local', 'git', 'github')", name="ck_sources_type"),
        CheckConstraint("origin IN ('config', 'api')", name="ck_sources_origin"),
        CheckConstraint(
            "validation_state IN ('pending', 'valid', 'denied', 'invalid')",
            name="ck_sources_validation_state",
        ),
    )


class IndexRevision(Base):
    __tablename__ = "index_revisions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    source_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    commit_sha: Mapped[str | None] = mapped_column(String(64))
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    stats: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "status IN ('staging', 'published', 'superseded', 'failed')",
            name="ck_index_revisions_status",
        ),
        Index(
            "uq_index_revisions_one_published",
            "source_id",
            unique=True,
            postgresql_where="status = 'published'",
        ),
        Index("ix_index_revisions_source_status", "source_id", "status"),
    )


class RevisionDocument(Base):
    """Membership of a document version in a revision (at most one version per path)."""

    __tablename__ = "revision_documents"

    revision_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("index_revisions.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        UniqueConstraint("revision_id", "relative_path", name="uq_revision_documents_path"),
        Index("ix_revision_documents_document", "document_id"),
    )


class IndexJob(Base):
    __tablename__ = "index_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    source_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    phase: Mapped[str | None] = mapped_column(String(32))
    progress: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    not_before: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    worker_id: Mapped[str | None] = mapped_column(String(128))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    requested_ref: Mapped[str | None] = mapped_column(String(255))
    resolved_commit_sha: Mapped[str | None] = mapped_column(String(64))
    revision_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    error_category: Mapped[str | None] = mapped_column(String(32))
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="ck_index_jobs_status",
        ),
        Index(
            "uq_index_jobs_one_active_per_source",
            "source_id",
            unique=True,
            postgresql_where="status IN ('queued', 'running')",
        ),
        Index("ix_index_jobs_status_created", "status", "created_at"),
        Index("ix_index_jobs_source_created", "source_id", "created_at"),
    )


class StorageCleanup(Base):
    """Deferred filesystem deletions (reconciled by the storage sweeper)."""

    __tablename__ = "storage_cleanup"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    path_key: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bytes_freed: Mapped[int | None] = mapped_column(BigInteger)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    __table_args__ = (
        CheckConstraint("kind IN ('git_cache', 'tmp_dir')", name="ck_storage_cleanup_kind"),
        CheckConstraint(
            "status IN ('pending', 'done', 'failed')", name="ck_storage_cleanup_status"
        ),
        Index(
            "uq_storage_cleanup_pending",
            "kind",
            "path_key",
            unique=True,
            postgresql_where="status = 'pending'",
        ),
    )


class Document(Base):
    """An immutable document *version*: one file's content under one index configuration.

    ``logical_id`` = uuid5(source, path) is the stable, API-visible document ID. ``id`` is
    the version's row ID (equal to ``logical_id`` for the first version of a path).
    """

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    logical_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    git_blob_sha: Mapped[str | None] = mapped_column(String(64))
    source_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    headings: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    # Hash of (parser version, chunk settings, embedding model). A change forces re-indexing.
    index_config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_revision: Mapped[str | None] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    source: Mapped[Source] = relationship(back_populates="documents")
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Chunk.chunk_index",
    )

    __table_args__ = (
        UniqueConstraint(
            "source_id",
            "relative_path",
            "content_hash",
            "index_config_hash",
            name="uq_documents_version",
        ),
        Index("ix_documents_logical_id", "logical_id"),
        CheckConstraint("relative_path NOT LIKE '/%'", name="ck_documents_relative_path"),
        Index("ix_documents_source_id", "source_id"),
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    # Denormalised for efficient source filtering; always equal to document.source_id.
    source_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    heading_context: Mapped[str | None] = mapped_column(Text)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding: Mapped[Any] = mapped_column(Vector(), nullable=False)
    search_tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(heading_context, '') || ' ' || text)",
            persisted=True,
        ),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    document: Mapped[Document] = relationship(back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
        CheckConstraint("start_line >= 1 AND end_line >= start_line", name="ck_chunks_lines"),
        CheckConstraint("length(text) > 0", name="ck_chunks_nonempty"),
        Index("ix_chunks_source_id", "source_id"),
        Index("ix_chunks_embedding_model", "embedding_model"),
    )
