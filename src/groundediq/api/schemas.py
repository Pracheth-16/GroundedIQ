"""Pydantic request/response schemas for the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- requests -------------------------------------------------------------------------
class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=10_000, description="Natural-language query.")
    top_k: int | None = Field(default=None, ge=1, le=50)
    source_id: uuid.UUID | None = None
    mode: Literal["semantic", "hybrid"] | None = None


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    source_id: uuid.UUID | None = None
    mode: Literal["semantic", "hybrid"] | None = None
    llm_provider: Literal["ollama", "grok"] | None = Field(
        default=None,
        description=(
            "LLM for this request only. Omitted/null uses DEFAULT_LLM_PROVIDER. Never falls "
            "back to another provider. 'grok' sends the question and retrieved evidence to xAI."
        ),
    )


class GitHubSourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repository_url: str = Field(
        min_length=1, max_length=300, description="https://github.com/<owner>/<repo>"
    )
    ref: str | None = Field(default=None, max_length=255, description="Branch, tag or commit SHA.")
    subdirectory: str | None = Field(default=None, max_length=512)


# --- responses ------------------------------------------------------------------------
class ChunkResult(_Out):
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
    similarity: float = Field(description="Cosine similarity (1 - pgvector cosine distance).")
    score: float = Field(description="Ranking score of the mode (cosine or RRF).")


class SearchResponse(BaseModel):
    query: str
    mode: str
    embedding_model: str
    min_score: float
    results: list[ChunkResult]
    source_id: str | None = None
    index_commit_sha: str | None = None


class CitationOut(_Out):
    chunk_id: str
    document_id: str
    source_id: str
    path: str
    start_line: int
    end_line: int
    heading_context: str | None
    quoted_evidence: str | None
    quote_verified: bool


class GroundingOut(_Out):
    citations_proposed: int
    citations_valid: int
    rejected: list[dict[str, str]]
    ignored_fields: list[str]


class AskResponse(BaseModel):
    answer: str
    insufficient_evidence: bool
    abstention_reason: str | None
    citations: list[CitationOut]
    retrieval_mode: str
    top_similarity: float | None
    min_score: float
    provider: str
    model: str
    grounding: GroundingOut
    evidence: list[ChunkResult]
    requested_provider: str | None = None
    llm_called: bool = False
    source_id: str | None = None
    index_commit_sha: str | None = None


class RevisionOut(_Out):
    id: str
    commit_sha: str | None
    published_at: datetime | None
    document_count: int
    chunk_count: int


class JobOut(_Out):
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


class SourceOut(_Out):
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
    published_revision: RevisionOut | None = None
    latest_job: JobOut | None = None


class GitHubSourceResponse(BaseModel):
    source_id: str
    job_id: str
    source_created: bool
    job_created: bool
    repository: str
    repo_identity: str
    requested_ref: str | None
    subdirectory: str | None
    access_policy: str
    validation_state: str
    resolved_commit_sha: str
    job_status: str


class RefreshResponse(BaseModel):
    source_id: str
    job_id: str
    job_created: bool


class CancelResponse(BaseModel):
    job_id: str
    status: str


class PurgeResponse(BaseModel):
    source_id: str
    purged: bool
    storage_cleanup: str


class DocumentOut(_Out):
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


class ChunkOut(_Out):
    id: str
    document_id: str
    source_id: str
    chunk_index: int
    heading_context: str | None
    start_line: int
    end_line: int
    text: str
    embedding_model: str


class DocumentDetailOut(_Out):
    source: SourceOut
    document: DocumentOut
    chunks: list[ChunkOut]
    truncated: bool


class ProviderOut(_Out):
    name: str
    model: str
    configured: bool
    is_remote: bool
    is_default: bool
    selectable: bool


class GitHubInfo(BaseModel):
    enabled: bool
    public_repositories_allowed: bool
    allowlisted_repositories: int
    client_header: str


class InfoResponse(BaseModel):
    app_env: str
    version: str
    llm_provider: str
    llm_model: str
    llm_is_remote: bool
    embedding_provider: str
    embedding_model: str
    retrieval_mode: str
    hybrid_enabled: bool
    default_top_k: int
    max_top_k: int
    min_score: float
    default_llm_provider: str = "ollama"
    llm_providers: list[ProviderOut] = []
    github: GitHubInfo | None = None
    index_worker_mode: str = "inprocess"


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class IndexReportOut(BaseModel):
    source_id: str
    source_name: str
    status: str
    revision: str | None
    discovered: int
    unchanged: int
    added: int
    changed: int
    deleted: int
    failed: int
    chunks_written: int
    errors: dict[str, str]
    rejected: dict[str, str]
    duration_seconds: float
    revision_id: str | None = None
    published: bool = False
    chunks_reused: int = 0
    error_code: str | None = None
    error_message: str | None = None
