"""Storage sweeper (retention / garbage collection) and safe source purge.

All cleanup is bounded per run, logged with counts, and safe under concurrent jobs:
* revisions/versions are removed only under the owning source's advisory lock;
* a Git cache is touched only under its repository lock and never while a job for that
  repository is queued or running;
* filesystem deletions are recorded in ``storage_cleanup`` first and retried until they
  succeed, so a crash or I/O error between the database commit and the delete is
  reconciled on the next sweep.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import IndexJob, IndexRevision, Source, StorageCleanup
from groundediq.db.session import session_scope
from groundediq.errors import (
    ForbiddenOperationError,
    GroundedIQError,
    IndexingInProgressError,
    SourceBusyError,
    SourceNotFoundError,
)
from groundediq.ingestion.github_fetch import GitHubService, cache_key, dir_size, repo_lock
from groundediq.ingestion.indexer import (
    delete_orphan_versions,
    delete_superseded_revisions,
    source_lock,
)
from groundediq.ingestion.jobs import JobQueue
from groundediq.logging_setup import get_logger
from groundediq.storage import StorageLayout, remove_tree

log = get_logger(__name__)

_CACHE_DIR_RE = re.compile(r"^[0-9a-f]{32}\.git$")
_TMP_DIR_RE = re.compile(r"^[0-9a-f-]{36}$")
MAX_ITEMS_PER_SWEEP = 200


@dataclass
class SweepReport:
    applied: bool
    staging_revisions_dropped: int = 0
    superseded_revisions_deleted: int = 0
    orphan_versions_deleted: int = 0
    git_refs_pruned: int = 0
    git_caches_deleted: int = 0
    git_cache_bytes_freed: int = 0
    tmp_dirs_deleted: int = 0
    cleanup_rows_completed: int = 0
    cleanup_rows_pending: int = 0
    skipped_busy: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _active_identities(session: Session) -> set[str]:
    return {
        str(identity)
        for identity in session.scalars(
            select(Source.repo_identity)
            .join(IndexJob, IndexJob.source_id == Source.id)
            .where(IndexJob.status.in_(("queued", "running")), Source.repo_identity.is_not(None))
        )
    }


class Maintenance:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        github: GitHubService | None,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._github = github
        self._layout = StorageLayout(settings)
        self._jobs = JobQueue(session_factory, settings)

    # ------------------------------------------------------------------ cleanup rows
    def schedule_cleanup(self, session: Session, kind: str, path_key: str) -> None:
        now = datetime.now(UTC)
        session.execute(
            pg_insert(StorageCleanup)
            .values(
                id=uuid.uuid4(),
                kind=kind,
                path_key=path_key,
                status="pending",
                attempts=0,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing()
        )

    def _path_for(self, kind: str, path_key: str) -> Any:
        if kind == "git_cache" and _CACHE_DIR_RE.match(path_key):
            return self._layout.git_mirrors / path_key
        if kind == "tmp_dir" and _TMP_DIR_RE.match(path_key):
            return self._layout.tmp / path_key
        return None  # never build a path from an unvalidated key

    def process_cleanup(self, report: SweepReport | None = None) -> SweepReport:
        report = report or SweepReport(applied=True)
        with session_scope(self._factory) as session:
            rows = list(
                session.scalars(
                    select(StorageCleanup)
                    .where(StorageCleanup.status == "pending")
                    .order_by(StorageCleanup.created_at)
                    .limit(MAX_ITEMS_PER_SWEEP)
                )
            )
            session.expunge_all()
        for row in rows:
            path = self._path_for(row.kind, row.path_key)
            status: str = "failed"
            freed: int | None = None
            error: str | None = "invalid path key"
            if path is not None:
                try:
                    if row.kind == "git_cache":
                        with session_scope(self._factory) as session:
                            busy = cache_key_in_use(session, row.path_key)
                        if busy:
                            # Re-registered since it was scheduled: the cache is needed again.
                            with session_scope(self._factory) as session:
                                db_row = session.get(StorageCleanup, row.id)
                                if db_row is not None:
                                    db_row.status = "done"
                                    db_row.last_error = "retained: cache in use again"
                            continue
                        with repo_lock(
                            self._factory, row.path_key.removesuffix(".git"), wait_seconds=1
                        ):
                            freed = remove_tree(path)
                    else:
                        freed = remove_tree(path)
                    status, error = "done", None
                except IndexingInProgressError:
                    report.skipped_busy += 1
                    continue
                except OSError as exc:
                    status, error = "pending", f"{type(exc).__name__}"
            with session_scope(self._factory) as session:
                db_row = session.get(StorageCleanup, row.id)
                if db_row is None:
                    continue
                db_row.attempts += 1
                db_row.status = (
                    status if (status != "pending" or db_row.attempts < 20) else "failed"
                )
                db_row.last_error = error
                db_row.bytes_freed = freed
            if status == "done":
                report.cleanup_rows_completed += 1
                if row.kind == "git_cache":
                    report.git_caches_deleted += 1
                    report.git_cache_bytes_freed += freed or 0
        with session_scope(self._factory) as session:
            report.cleanup_rows_pending = int(
                session.scalar(
                    select(func.count())
                    .select_from(StorageCleanup)
                    .where(StorageCleanup.status == "pending")
                )
                or 0
            )
        return report

    # ------------------------------------------------------------------ sweep
    def sweep(self, *, apply: bool = True) -> SweepReport:
        report = SweepReport(applied=apply)
        started = time.monotonic()
        if apply:
            report.staging_revisions_dropped = self._jobs.drop_orphan_staging()
        with session_scope(self._factory) as session:
            source_ids = list(session.scalars(select(Source.id)))
        for source_id in source_ids[:MAX_ITEMS_PER_SWEEP]:
            if not apply:
                continue
            try:
                with source_lock(self._factory, source_id, purpose="sweep"):
                    report.superseded_revisions_deleted += delete_superseded_revisions(
                        self._factory, source_id, self._settings.index_retain_previous_revisions
                    )
                    report.orphan_versions_deleted += delete_orphan_versions(
                        self._factory, source_id
                    )
            except IndexingInProgressError:
                report.skipped_busy += 1
        self._sweep_git_caches(report, apply=apply)
        self._sweep_tmp(report, apply=apply)
        if apply:
            self.process_cleanup(report)
        log.info("storage_sweep", seconds=round(time.monotonic() - started, 2), **report.as_dict())
        return report

    def _sweep_git_caches(self, report: SweepReport, *, apply: bool) -> None:
        mirrors = self._layout.git_mirrors
        if not mirrors.exists():
            return
        with session_scope(self._factory) as session:
            rows = session.execute(
                select(Source.repo_identity).where(Source.repo_identity.is_not(None)).distinct()
            ).all()
            referenced = {cache_key(str(r[0])): str(r[0]) for r in rows}
            busy = {cache_key(i) for i in _active_identities(session)}
            keep_commits: dict[str, set[str]] = {}
            for identity, sha in session.execute(
                select(Source.repo_identity, IndexRevision.commit_sha)
                .join(IndexRevision, IndexRevision.source_id == Source.id)
                .where(Source.repo_identity.is_not(None), IndexRevision.commit_sha.is_not(None))
            ):
                keep_commits.setdefault(cache_key(str(identity)), set()).add(str(sha))
        caches = sorted(
            (p for p in mirrors.iterdir() if p.is_dir() and _CACHE_DIR_RE.match(p.name)),
            key=lambda p: p.stat().st_mtime,
        )[:MAX_ITEMS_PER_SWEEP]
        ttl = self._settings.git_cache_ttl_days * 86_400
        now = time.time()
        sizes: dict[str, int] = {}
        for path in caches:
            key = path.name.removesuffix(".git")
            if key in busy:
                report.skipped_busy += 1
                continue
            unreferenced = key not in referenced
            if unreferenced and now - path.stat().st_mtime > ttl:
                report.notes.append(f"cache {key[:8]} unreferenced past TTL")
                if apply:
                    with session_scope(self._factory) as session:
                        self.schedule_cleanup(session, "git_cache", path.name)
                continue
            if not unreferenced and apply and self._github is not None:
                try:
                    with repo_lock(self._factory, key, wait_seconds=1):
                        report.git_refs_pruned += self._github.prune_refs(
                            referenced[key], keep_commits.get(key, set())
                        )
                except (IndexingInProgressError, GroundedIQError, OSError):
                    report.skipped_busy += 1
            sizes[path.name] = dir_size(path)
        total = sum(sizes.values())
        cap = self._settings.git_cache_max_bytes
        if total > cap:
            # Evict least-recently-used caches (unreferenced first). A referenced cache that
            # is evicted is simply re-fetched by its next job.
            order = sorted(
                sizes,
                key=lambda name: (name.removesuffix(".git") in referenced,
                                  (mirrors / name).stat().st_mtime),
            )  # fmt: skip
            for name in order:
                if total <= cap:
                    break
                report.notes.append(f"evict {name[:8]} (cache size cap)")
                if apply:
                    key = name.removesuffix(".git")
                    if key in referenced:
                        try:
                            with repo_lock(self._factory, key, wait_seconds=1):
                                freed = remove_tree(mirrors / name)
                            report.git_caches_deleted += 1
                            report.git_cache_bytes_freed += freed
                        except (IndexingInProgressError, OSError):
                            report.skipped_busy += 1
                            continue
                    else:
                        with session_scope(self._factory) as session:
                            self.schedule_cleanup(session, "git_cache", name)
                total -= sizes[name]

    def _sweep_tmp(self, report: SweepReport, *, apply: bool) -> None:
        tmp = self._layout.tmp
        if not tmp.exists():
            return
        with session_scope(self._factory) as session:
            running = {
                str(j)
                for j in session.scalars(select(IndexJob.id).where(IndexJob.status == "running"))
            }
        for path in list(tmp.iterdir())[:MAX_ITEMS_PER_SWEEP]:
            if not (path.is_dir() and _TMP_DIR_RE.match(path.name)) or path.name in running:
                continue
            if apply:
                remove_tree(path)
            report.tmp_dirs_deleted += 1

    # ------------------------------------------------------------------ purge
    def purge_source(self, source_id: uuid.UUID) -> dict[str, Any]:
        """Delete an API-registered source and everything only it owns."""
        try:
            with (
                source_lock(self._factory, source_id, purpose="purge"),
                session_scope(self._factory) as session,
            ):
                source = session.execute(
                    select(Source).where(Source.id == source_id).with_for_update()
                ).scalar_one_or_none()
                if source is None:
                    raise SourceNotFoundError("source not found")
                if source.origin != "api":
                    raise ForbiddenOperationError(
                        "config source",
                        code="source_not_deletable",
                        public_message=(
                            "Sources defined in sources.toml are removed by editing the file "
                            "and running `groundediq purge-source`."
                        ),
                    )
                jobs = list(
                    session.scalars(
                        select(IndexJob)
                        .where(
                            IndexJob.source_id == source_id,
                            IndexJob.status.in_(("queued", "running")),
                        )
                        .with_for_update()
                    )
                )
                if any(j.status == "running" for j in jobs):
                    raise SourceBusyError("job running")
                identity = source.repo_identity
                session.execute(delete(Source).where(Source.id == source_id))
                shared = 0
                if identity:
                    shared = int(
                        session.scalar(
                            select(func.count())
                            .select_from(Source)
                            .where(Source.repo_identity == identity)
                        )
                        or 0
                    )
                    if shared == 0:
                        self.schedule_cleanup(session, "git_cache", f"{cache_key(identity)}.git")
        except IndexingInProgressError as exc:
            raise SourceBusyError("source locked") from exc
        cleanup = "not_needed"
        if identity and shared == 0:
            report = self.process_cleanup()
            cleanup = "done" if report.cleanup_rows_pending == 0 else "pending"
        elif identity:
            cleanup = "shared_cache_retained"
        log.info("source_purged", source_id=str(source_id), storage_cleanup=cleanup)
        return {"source_id": str(source_id), "purged": True, "storage_cleanup": cleanup}


def cache_key_in_use(session: Session, cache_dir_name: str) -> bool:
    key = cache_dir_name.removesuffix(".git")
    for identity in session.scalars(
        select(Source.repo_identity).where(Source.repo_identity.is_not(None))
    ):
        if cache_key(str(identity)) == key:
            return True
    return False
