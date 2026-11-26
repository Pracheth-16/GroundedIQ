"""Incremental, versioned, failure-safe indexing of one source.

Readers only ever see a source's *published* revision. A run never modifies it:

1. Take the per-source PostgreSQL advisory lock (cross-process; prevents concurrent runs).
2. Take a complete snapshot of the source (local scan, configured Git checkout, or GitHub
   tree). If that fails, stop: nothing in the database changes.
3. Plan against the published revision:
   * unchanged files (same blob SHA, or same content hash, and same index config) are
     *linked* into the new revision - same document version, same chunk IDs, no work;
   * a file whose exact content+config already exists as a version (e.g. a revert) is
     linked to that version;
   * a renamed/copied file reuses the embeddings of an identical version at another path;
   * only genuinely new content is parsed and embedded;
   * unreadable files keep their previously published version;
   * files missing from a *complete* snapshot are simply not linked (deleted).
4. Build everything in a *staging* revision; embeddings are computed outside transactions.
5. Publish atomically in one transaction (staging -> published, previous -> superseded,
   ``sources.published_revision_id`` moved). Any failure before this point deletes the
   staging revision and leaves the published one untouched.
6. Garbage-collect superseded revisions beyond retention and orphaned document versions.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from sqlalchemy import delete, exists, insert, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import (
    Chunk,
    Document,
    IndexRevision,
    RevisionDocument,
    Source,
)
from groundediq.db.session import session_scope
from groundediq.embeddings.base import EmbeddingProvider
from groundediq.errors import (
    EmbeddingError,
    GitFetchBlockedError,
    GitHubAccessError,
    GitHubPolicyError,
    GitHubValidationError,
    GroundedIQError,
    IndexingInProgressError,
    JobCancelledError,
    ResourceLimitError,
    SourceNotFoundError,
    SourceScanError,
    StorageError,
    UnsafeGitURLError,
    UnsafePathError,
)
from groundediq.ids import NAMESPACE, chunk_id_for, document_id_for, sha256_text
from groundediq.ingestion.git import checkout_repository
from groundediq.ingestion.markdown import PARSER_VERSION, ParsedDocument, parse_markdown
from groundediq.ingestion.paths import resolve_allowed_root, scan_markdown
from groundediq.ingestion.snapshot import Snapshot, SnapshotEntry, SnapshotReadError
from groundediq.logging_setup import get_logger

log = get_logger(__name__)

ProgressFn = Callable[[str, dict[str, Any]], None]
CancelFn = Callable[[], bool]

# Errors that mean "this run could not take a complete, policy-compliant snapshot".
SNAPSHOT_ERRORS: tuple[type[GroundedIQError], ...] = (
    SourceScanError,
    UnsafePathError,
    UnsafeGitURLError,
    GitHubValidationError,
    GitHubPolicyError,
    GitHubAccessError,
    GitFetchBlockedError,
    ResourceLimitError,
    StorageError,
)


class GitHubSnapshotter(Protocol):
    def snapshot(
        self, source: Source, progress: ProgressFn
    ) -> AbstractContextManager[Snapshot]: ...


@dataclass
class IndexReport:
    source_id: str
    source_name: str
    status: Literal["success", "partial", "failed", "skipped"] = "success"
    revision: str | None = None
    revision_id: str | None = None
    published: bool = False
    discovered: int = 0
    unchanged: int = 0
    added: int = 0
    changed: int = 0
    deleted: int = 0
    failed: int = 0
    chunks_written: int = 0
    chunks_reused: int = 0
    errors: dict[str, str] = field(default_factory=dict)
    # Machine-readable reason per failed path (e.g. "embedding_error"); lets the job
    # worker tell transient failures (retry) from content problems (don't).
    failure_codes: dict[str, str] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    duration_seconds: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class _Version:
    id: uuid.UUID
    content_hash: str
    config_hash: str
    blob_sha: str | None


def index_config_hash(settings: Settings, embedding_model_id: str) -> str:
    return sha256_text(
        f"{PARSER_VERSION}|{settings.chunk_size}|{settings.chunk_overlap}|{embedding_model_id}"
    )


def _lock_key(source_id: uuid.UUID) -> int:
    # Signed 64-bit key derived from the UUID for pg_advisory_lock.
    return int.from_bytes(source_id.bytes[:8], "big", signed=True)


@contextmanager
def source_lock(
    factory: sessionmaker[Session], source_id: uuid.UUID, *, purpose: str = "indexing"
) -> Iterator[None]:
    """Session-level advisory lock held for the duration of the block (cross-process)."""
    session = factory()
    try:
        got = session.execute(
            text("SELECT pg_try_advisory_lock(:k)"), {"k": _lock_key(source_id)}
        ).scalar_one()
        session.commit()
        if not got:
            raise IndexingInProgressError(f"source {source_id} is locked ({purpose})")
        try:
            yield
        finally:
            session.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _lock_key(source_id)})
            session.commit()
    finally:
        session.close()


def _noop_progress(_phase: str, _data: dict[str, Any]) -> None:
    return None


def _never_cancel() -> bool:
    return False


class Indexer:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedder: EmbeddingProvider,
        settings: Settings,
        *,
        github: GitHubSnapshotter | None = None,
    ) -> None:
        self._factory = session_factory
        self._embedder = embedder
        self._settings = settings
        self._github = github

    # ------------------------------------------------------------------ public API
    def index_source(
        self,
        source_id: uuid.UUID,
        *,
        job_id: uuid.UUID | None = None,
        progress: ProgressFn | None = None,
        should_cancel: CancelFn | None = None,
    ) -> IndexReport:
        progress = progress or _noop_progress
        should_cancel = should_cancel or _never_cancel
        started = time.monotonic()
        with session_scope(self._factory) as session:
            source = session.get(Source, source_id)
            if source is None:
                raise SourceNotFoundError(f"unknown source {source_id}")
            session.expunge(source)
        report = IndexReport(source_id=str(source.id), source_name=source.name)
        if not source.enabled:
            report.status = "skipped"
            return report

        with source_lock(self._factory, source.id):
            try:
                progress("resolving", {})
                with self._snapshot(source, progress) as snap:
                    report.revision = snap.revision
                    self._apply(source, snap, report, job_id, progress, should_cancel)
            except SNAPSHOT_ERRORS as exc:
                report.status = "failed"
                report.errors["<source>"] = str(exc)
                report.error_code = exc.code
                report.error_message = exc.public_message
                self._record_failure(source.id, report)
                log.warning("index_failed", source=source.name, code=exc.code)
                report.duration_seconds = round(time.monotonic() - started, 3)
                return report

        report.duration_seconds = round(time.monotonic() - started, 3)
        log.info(
            "index_complete",
            source=source.name,
            status=report.status,
            published=report.published,
            discovered=report.discovered,
            unchanged=report.unchanged,
            added=report.added,
            changed=report.changed,
            deleted=report.deleted,
            failed=report.failed,
            chunks_written=report.chunks_written,
            chunks_reused=report.chunks_reused,
        )
        return report

    # ------------------------------------------------------------------ snapshot
    @contextmanager
    def _snapshot(self, source: Source, progress: ProgressFn) -> Iterator[Snapshot]:
        if source.source_type == "local":
            root = resolve_allowed_root(source.location, self._settings)
            progress("scanning", {})
            yield Snapshot.from_scan(scan_markdown(root, self._settings))
        elif source.source_type == "git":
            progress("fetching", {})
            with checkout_repository(
                url=source.location,
                ref=source.git_ref,
                subdirectory=source.subdirectory,
                source_name=source.name,
                settings=self._settings,
            ) as checkout:
                progress("scanning", {})
                yield Snapshot.from_scan(
                    scan_markdown(checkout.root, self._settings), checkout.revision
                )
        elif source.source_type == "github":
            if self._github is None:
                raise GitFetchBlockedError(
                    "no GitHub snapshotter configured",
                    public_message="GitHub ingestion is not available in this process.",
                )
            with self._github.snapshot(source, progress) as snap:
                yield snap
        else:  # pragma: no cover - guarded by a DB check constraint
            raise SourceScanError(f"unknown source type {source.source_type}")

    # ------------------------------------------------------------------ planning
    def _published(
        self, session: Session, source: Source
    ) -> tuple[IndexRevision | None, dict[str, _Version]]:
        current = session.get(Source, source.id)
        if current is None:
            raise SourceNotFoundError("source was deleted")
        if current.published_revision_id is None:
            return None, {}
        revision = session.get(IndexRevision, current.published_revision_id)
        rows = session.execute(
            select(
                RevisionDocument.relative_path,
                Document.id,
                Document.content_hash,
                Document.index_config_hash,
                Document.git_blob_sha,
            )
            .join(Document, Document.id == RevisionDocument.document_id)
            .where(RevisionDocument.revision_id == current.published_revision_id)
        ).all()
        return revision, {
            path: _Version(id=doc_id, content_hash=ch, config_hash=cfg, blob_sha=blob)
            for path, doc_id, ch, cfg, blob in rows
        }

    def _apply(
        self,
        source: Source,
        snap: Snapshot,
        report: IndexReport,
        job_id: uuid.UUID | None,
        progress: ProgressFn,
        should_cancel: CancelFn,
    ) -> None:
        config_hash = index_config_hash(self._settings, self._embedder.model_id)
        report.rejected = dict(snap.rejected)
        report.discovered = len(snap.entries) + len(snap.failed)

        with session_scope(self._factory) as session:
            published, prior = self._published(session, source)
            published_id = published.id if published else None
            published_commit = published.commit_sha if published else None
            session.expunge_all()

        links: dict[str, uuid.UUID] = {}
        pending: list[SnapshotEntry] = []
        for path, reason in snap.failed.items():
            report.failed += 1
            report.errors[path] = reason
            report.failure_codes[path] = "file_unreadable"
            if path in prior:  # keep the last known-good version of this file
                links[path] = prior[path].id
        for entry in snap.entries:
            p = prior.get(entry.relative_path)
            if p is not None and p.config_hash == config_hash:
                same_blob = entry.blob_sha is not None and entry.blob_sha == p.blob_sha
                same_text = entry.text is not None and sha256_text(entry.text) == p.content_hash
                if same_blob or same_text:
                    links[entry.relative_path] = p.id
                    report.unchanged += 1
                    continue
            pending.append(entry)
        deleted = set(prior) - snap.seen_paths
        report.deleted = len(deleted)

        nothing_changed = (
            published_id is not None
            and not pending
            and not deleted
            and snap.revision == published_commit
        )
        if nothing_changed:
            report.status = "success" if report.failed == 0 else "partial"
            report.revision_id = str(published_id)
            self._record_success(source.id, report, snap.revision)
            progress("done", {"files_total": report.discovered, "files_done": report.discovered})
            return

        revision_id = uuid.uuid4()
        with session_scope(self._factory) as session:
            session.add(
                IndexRevision(
                    id=revision_id,
                    source_id=source.id,
                    status="staging",
                    commit_sha=snap.revision,
                    config_hash=config_hash,
                    job_id=job_id,
                    stats={},
                )
            )
        report.revision_id = str(revision_id)
        try:
            self._link_many(revision_id, links)
            total = len(pending)
            for done, entry in enumerate(pending, start=1):
                if should_cancel():
                    raise JobCancelledError("cancelled during indexing")
                progress(
                    "embedding",
                    {
                        "files_total": report.discovered,
                        "files_done": report.unchanged + done - 1,
                        "pending": total,
                    },
                )
                self._index_entry(source, entry, prior, revision_id, config_hash, snap, report)
            if should_cancel():
                raise JobCancelledError("cancelled before publication")
            if report.failed and report.failed == report.discovered:
                # Nothing from this run could be indexed. Publishing would at best repeat
                # the current index and at worst publish an empty one, so keep what is
                # published and report a failure.
                self._discard_revision(source.id, revision_id)
                codes = set(report.failure_codes.values())
                report.status = "failed"
                report.revision_id = None
                report.error_code = codes.pop() if len(codes) == 1 else "no_files_indexed"
                report.error_message = (
                    f"None of the {report.discovered} file(s) could be indexed; "
                    "the published index is unchanged."
                )
                self._record_failure(source.id, report)
                log.warning("index_nothing_indexable", source=source.name, code=report.error_code)
                return
            progress("publishing", {})
            self._publish(source.id, revision_id, published_id, snap.revision, report)
        except BaseException:
            self._discard_revision(source.id, revision_id)
            raise
        report.published = True
        report.status = "success" if report.failed == 0 else "partial"
        self._garbage_collect(source.id)
        progress("done", {"files_total": report.discovered, "files_done": report.discovered})

    # ------------------------------------------------------------------ per-entry work
    def _index_entry(
        self,
        source: Source,
        entry: SnapshotEntry,
        prior: dict[str, _Version],
        revision_id: uuid.UUID,
        config_hash: str,
        snap: Snapshot,
        report: IndexReport,
    ) -> None:
        path = entry.relative_path
        previous = prior.get(path)
        try:
            content = entry.read()
        except SnapshotReadError as exc:
            report.failed += 1
            report.errors[path] = str(exc)
            report.failure_codes[path] = "file_unreadable"
            if previous is not None:
                self._link_many(revision_id, {path: previous.id})
            return
        content_hash = sha256_text(content)

        # 1. Identical version of this path already exists (e.g. a revert): link it.
        with session_scope(self._factory) as session:
            existing = session.scalar(
                select(Document.id).where(
                    Document.source_id == source.id,
                    Document.relative_path == path,
                    Document.content_hash == content_hash,
                    Document.index_config_hash == config_hash,
                )
            )
            donor = None
            if existing is None:
                # 2. Same content at another path: reuse its chunks and embeddings.
                donor = session.scalar(
                    select(Document.id)
                    .where(
                        Document.source_id == source.id,
                        Document.content_hash == content_hash,
                        Document.index_config_hash == config_hash,
                    )
                    .limit(1)
                )
        if existing is not None:
            self._link_many(revision_id, {path: existing})
            report.chunks_reused += self._chunk_count(existing)
            self._count_change(report, previous)
            return

        try:
            parsed = parse_markdown(
                content,
                path,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            vectors: list[Any] | None = None
            if donor is None:
                vectors = self._embedder.embed_documents(
                    [c.embedding_input() for c in parsed.chunks]
                )
            written, reused = self._write_version(
                source.id,
                path,
                entry,
                content_hash,
                config_hash,
                snap.revision,
                parsed,
                vectors,
                donor,
                revision_id,
            )
        except GroundedIQError as exc:
            report.failed += 1
            report.errors[path] = exc.public_message
            report.failure_codes[path] = exc.code
            log.warning("document_index_failed", path=path, code=exc.code)
            if previous is not None:
                self._link_many(revision_id, {path: previous.id})
            return
        report.chunks_written += written
        report.chunks_reused += reused
        self._count_change(report, previous)

    @staticmethod
    def _count_change(report: IndexReport, previous: _Version | None) -> None:
        if previous is None:
            report.added += 1
        else:
            report.changed += 1

    def _chunk_count(self, document_id: uuid.UUID) -> int:
        with session_scope(self._factory) as session:
            doc = session.get(Document, document_id)
            return doc.chunk_count if doc else 0

    def _version_id(
        self, session: Session, logical: uuid.UUID, content_hash: str, config_hash: str
    ) -> uuid.UUID:
        # The first version of a path keeps the historical ID uuid5(source, path), so
        # existing citations/evaluation IDs remain valid; later versions are content-derived.
        if session.get(Document, logical) is None:
            return logical
        return uuid.uuid5(NAMESPACE, f"docver:{logical}:{content_hash}:{config_hash}")

    def _write_version(
        self,
        source_id: uuid.UUID,
        path: str,
        entry: SnapshotEntry,
        content_hash: str,
        config_hash: str,
        commit: str | None,
        parsed: ParsedDocument,
        vectors: list[Any] | None,
        donor: uuid.UUID | None,
        revision_id: uuid.UUID,
    ) -> tuple[int, int]:
        """Create one document version + its chunks + its revision link in one transaction."""
        now = datetime.now(UTC)
        model_id = self._embedder.model_id
        logical = document_id_for(source_id, path)
        with session_scope(self._factory) as session:
            version_id = self._version_id(session, logical, content_hash, config_hash)
            session.add(
                Document(
                    id=version_id,
                    logical_id=logical,
                    source_id=source_id,
                    relative_path=path,
                    title=parsed.title,
                    headings=[h.as_dict() for h in parsed.headings],
                    content_hash=content_hash,
                    index_config_hash=config_hash,
                    source_revision=commit,
                    git_blob_sha=entry.blob_sha,
                    size_bytes=entry.size_bytes,
                    chunk_count=len(parsed.chunks),
                    last_indexed_at=now,
                )
            )
            session.flush()
            reused = 0
            if donor is not None:
                # Identical content => identical chunk boundaries; copy text+vectors.
                donor_chunks = {
                    c.chunk_index: c
                    for c in session.scalars(select(Chunk).where(Chunk.document_id == donor))
                }
                if len(donor_chunks) != len(parsed.chunks):  # pragma: no cover - defensive
                    raise SourceScanError("donor chunk mismatch")
                embeddings = [donor_chunks[d.index].embedding for d in parsed.chunks]
                reused = len(parsed.chunks)
            else:
                if vectors is None:  # pragma: no cover - guarded by caller
                    raise EmbeddingError("no vectors computed")
                embeddings = list(vectors)
            session.add_all(
                Chunk(
                    id=chunk_id_for(version_id, draft.index, draft.content_hash),
                    document_id=version_id,
                    source_id=source_id,
                    chunk_index=draft.index,
                    text=draft.text,
                    heading_context=draft.heading_context,
                    start_line=draft.start_line,
                    end_line=draft.end_line,
                    content_hash=draft.content_hash,
                    embedding_model=model_id,
                    embedding=vector,
                    created_at=now,
                )
                for draft, vector in zip(parsed.chunks, embeddings, strict=True)
            )
            session.add(
                RevisionDocument(
                    revision_id=revision_id, document_id=version_id, relative_path=path
                )
            )
        written = 0 if donor is not None else len(parsed.chunks)
        return written, reused

    def _link_many(self, revision_id: uuid.UUID, links: dict[str, uuid.UUID]) -> None:
        if not links:
            return
        rows = [
            {"revision_id": revision_id, "document_id": doc_id, "relative_path": path}
            for path, doc_id in links.items()
        ]
        with session_scope(self._factory) as session:
            for start in range(0, len(rows), 500):
                session.execute(insert(RevisionDocument), rows[start : start + 500])

    # ------------------------------------------------------------------ publication
    def _publish(
        self,
        source_id: uuid.UUID,
        revision_id: uuid.UUID,
        expected_published: uuid.UUID | None,
        commit: str | None,
        report: IndexReport,
    ) -> None:
        now = datetime.now(UTC)
        with session_scope(self._factory) as session:
            source = session.execute(
                select(Source).where(Source.id == source_id).with_for_update()
            ).scalar_one_or_none()
            if source is None:
                raise SourceNotFoundError("source was deleted during indexing")
            if source.published_revision_id != expected_published:
                raise IndexingInProgressError("published revision changed concurrently")
            if expected_published is not None:
                session.execute(
                    update(IndexRevision)
                    .where(IndexRevision.id == expected_published)
                    .values(status="superseded")
                )
                session.flush()
            stats = {
                k: getattr(report, k)
                for k in ("discovered", "unchanged", "added", "changed", "deleted", "failed")
            }
            session.execute(
                update(IndexRevision)
                .where(IndexRevision.id == revision_id)
                .values(status="published", published_at=now, stats=stats)
            )
            source.published_revision_id = revision_id
            source.last_index_status = "success" if report.failed == 0 else "partial"
            source.last_index_error = None if report.failed == 0 else _summarise(report.errors)
            if report.failed == 0:
                source.last_indexed_at = now
                source.last_indexed_revision = commit
        log.info("revision_published", source_id=str(source_id), revision_id=str(revision_id))

    def _discard_revision(self, source_id: uuid.UUID, revision_id: uuid.UUID) -> None:
        """Remove a staging revision and any versions only it referenced. Never touches
        the published revision."""
        try:
            with session_scope(self._factory) as session:
                session.execute(
                    delete(IndexRevision).where(
                        IndexRevision.id == revision_id, IndexRevision.status != "published"
                    )
                )
            self._delete_orphan_versions(source_id)
        except GroundedIQError:
            log.error("staging_cleanup_failed", revision_id=str(revision_id))

    def _garbage_collect(self, source_id: uuid.UUID) -> None:
        try:
            delete_superseded_revisions(
                self._factory, source_id, self._settings.index_retain_previous_revisions
            )
            self._delete_orphan_versions(source_id)
        except GroundedIQError:
            log.error("post_publish_gc_failed", source_id=str(source_id))

    def _delete_orphan_versions(self, source_id: uuid.UUID) -> int:
        return delete_orphan_versions(self._factory, source_id)

    # ------------------------------------------------------------------ status
    def _record_success(
        self, source_id: uuid.UUID, report: IndexReport, commit: str | None
    ) -> None:
        with session_scope(self._factory) as session:
            source = session.get(Source, source_id)
            if source is None:
                return
            source.last_index_status = report.status
            if report.failed == 0:
                source.last_indexed_at = datetime.now(UTC)
                source.last_indexed_revision = commit
                source.last_index_error = None
            else:
                source.last_index_error = _summarise(report.errors)

    def _record_failure(self, source_id: uuid.UUID, report: IndexReport) -> None:
        with session_scope(self._factory) as session:
            source = session.get(Source, source_id)
            if source is None:
                return
            source.last_index_status = "failed"
            source.last_index_error = _summarise(report.errors)


def _summarise(errors: dict[str, str]) -> str:
    return "; ".join(f"{k}: {v}" for k, v in errors.items())[:2000]


def delete_superseded_revisions(
    factory: sessionmaker[Session], source_id: uuid.UUID, retain: int
) -> int:
    """Delete superseded revisions beyond the newest ``retain`` ones."""
    with session_scope(factory) as session:
        ids = list(
            session.scalars(
                select(IndexRevision.id)
                .where(IndexRevision.source_id == source_id, IndexRevision.status == "superseded")
                .order_by(
                    IndexRevision.published_at.desc().nulls_last(), IndexRevision.created_at.desc()
                )
                .offset(retain)
            )
        )
        if ids:
            session.execute(delete(IndexRevision).where(IndexRevision.id.in_(ids)))
        return len(ids)


def delete_orphan_versions(factory: sessionmaker[Session], source_id: uuid.UUID) -> int:
    """Delete document versions of a source that no revision references (chunks cascade)."""
    with session_scope(factory) as session:
        result = session.execute(
            delete(Document).where(
                Document.source_id == source_id,
                ~exists().where(RevisionDocument.document_id == Document.id),
            )
        )
        return int(getattr(result, "rowcount", 0) or 0)
