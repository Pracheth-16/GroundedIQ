"""PostgreSQL-backed indexing job queue.

* At most one queued/running job per source (partial unique index); a duplicate request
  returns the existing active job (idempotent).
* Workers claim jobs with ``FOR UPDATE SKIP LOCKED`` and hold a *lease* that a heartbeat
  renews. A job whose lease expires (worker crash, host sleep) is recovered: re-queued
  with backoff while attempts remain, otherwise failed with ``worker_lost``.
* Cancellation is cooperative: queued jobs are cancelled immediately; running jobs get
  ``cancel_requested`` and the worker stops at the next checkpoint, discarding its
  staging revision. The published index is never touched by a cancelled job.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import IndexJob, IndexRevision
from groundediq.db.session import session_scope
from groundediq.errors import JobNotCancellableError, JobNotFoundError
from groundediq.logging_setup import get_logger

log = get_logger(__name__)

ACTIVE = ("queued", "running")


@dataclass(frozen=True)
class ClaimedJob:
    id: uuid.UUID
    source_id: uuid.UUID
    attempt: int
    max_attempts: int


def _now() -> datetime:
    return datetime.now(UTC)


class JobQueue:
    def __init__(self, session_factory: sessionmaker[Session], settings: Settings) -> None:
        self._factory = session_factory
        self._settings = settings

    # -- creation ---------------------------------------------------------------------
    def active_job(self, session: Session, source_id: uuid.UUID) -> IndexJob | None:
        return session.scalars(
            select(IndexJob).where(IndexJob.source_id == source_id, IndexJob.status.in_(ACTIVE))
        ).first()

    def enqueue(self, source_id: uuid.UUID, requested_ref: str | None) -> tuple[uuid.UUID, bool]:
        """Create a queued job, or return the existing active one. (job_id, created)."""
        with session_scope(self._factory) as session:
            existing = self.active_job(session, source_id)
            if existing is not None:
                return existing.id, False
        job_id = uuid.uuid4()
        try:
            with session_scope(self._factory) as session:
                session.add(
                    IndexJob(
                        id=job_id,
                        source_id=source_id,
                        status="queued",
                        requested_ref=requested_ref,
                        max_attempts=self._settings.index_job_max_attempts,
                        progress={},
                    )
                )
        except IntegrityError:
            # Lost a race with a concurrent request: the unique index kept one job.
            with session_scope(self._factory) as session:
                existing = self.active_job(session, source_id)
                if existing is None:
                    raise
                return existing.id, False
        log.info("job_enqueued", job_id=str(job_id), source_id=str(source_id))
        return job_id, True

    # -- worker side --------------------------------------------------------------------
    def claim(self, worker_id: str) -> ClaimedJob | None:
        lease = self._settings.index_job_lease_seconds
        with session_scope(self._factory) as session:
            row = session.execute(
                text(
                    """
                    UPDATE index_jobs SET status = 'running', attempt = attempt + 1,
                        worker_id = :worker, phase = 'starting',
                        lease_expires_at = now() + make_interval(secs => :lease),
                        started_at = coalesce(started_at, now()), updated_at = now(),
                        error_category = NULL, error_code = NULL, error_message = NULL
                    WHERE id = (
                        SELECT id FROM index_jobs
                        WHERE status = 'queued' AND NOT cancel_requested
                          AND (not_before IS NULL OR not_before <= now())
                        ORDER BY created_at
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1)
                    RETURNING id, source_id, attempt, max_attempts
                    """
                ),
                {"worker": worker_id, "lease": lease},
            ).first()
        if row is None:
            return None
        return ClaimedJob(id=row[0], source_id=row[1], attempt=row[2], max_attempts=row[3])

    def heartbeat(self, job_id: uuid.UUID, worker_id: str) -> bool:
        lease = self._settings.index_job_lease_seconds
        with session_scope(self._factory) as session:
            result = session.execute(
                text(
                    "UPDATE index_jobs "
                    "SET lease_expires_at = now() + make_interval(secs => :lease), "
                    "updated_at = now() "
                    "WHERE id = :id AND worker_id = :worker AND status = 'running'"
                ),
                {"lease": lease, "id": job_id, "worker": worker_id},
            )
            return bool(getattr(result, "rowcount", 0))

    def update_progress(self, job_id: uuid.UUID, phase: str, progress: dict[str, Any]) -> None:
        with session_scope(self._factory) as session:
            session.execute(
                update(IndexJob)
                .where(IndexJob.id == job_id, IndexJob.status == "running")
                .values(phase=phase, progress=progress, updated_at=_now())
            )

    def cancel_requested(self, job_id: uuid.UUID) -> bool:
        with session_scope(self._factory) as session:
            value = session.scalar(select(IndexJob.cancel_requested).where(IndexJob.id == job_id))
            return value is None or bool(value)  # a deleted job counts as cancelled

    def finish(
        self,
        job_id: uuid.UUID,
        worker_id: str,
        *,
        status: str,
        category: str | None = None,
        code: str | None = None,
        message: str | None = None,
        commit: str | None = None,
        revision_id: str | None = None,
        progress: dict[str, Any] | None = None,
    ) -> None:
        values: dict[str, Any] = {
            "status": status,
            "phase": "done" if status == "succeeded" else status,
            "finished_at": _now(),
            "lease_expires_at": None,
            "error_category": category,
            "error_code": code,
            "error_message": message,
            "updated_at": _now(),
        }
        if commit:
            values["resolved_commit_sha"] = commit
        if revision_id:
            values["revision_id"] = uuid.UUID(revision_id)
        if progress is not None:
            values["progress"] = progress
        with session_scope(self._factory) as session:
            session.execute(
                update(IndexJob)
                .where(IndexJob.id == job_id, IndexJob.worker_id == worker_id)
                .values(**values)
            )

    def retry_later(
        self, job_id: uuid.UUID, worker_id: str, attempt: int, *, code: str, message: str
    ) -> None:
        delay = min(300, 15 * (2 ** max(0, attempt - 1)))
        with session_scope(self._factory) as session:
            session.execute(
                update(IndexJob)
                .where(IndexJob.id == job_id, IndexJob.worker_id == worker_id)
                .values(
                    status="queued",
                    phase="retry_wait",
                    lease_expires_at=None,
                    worker_id=None,
                    not_before=_now() + timedelta(seconds=delay),
                    error_category="transient",
                    error_code=code,
                    error_message=message,
                    updated_at=_now(),
                )
            )

    def release_for_shutdown(self, job_id: uuid.UUID, worker_id: str) -> None:
        """Graceful shutdown: put the job back without consuming an attempt."""
        with session_scope(self._factory) as session:
            session.execute(
                update(IndexJob)
                .where(
                    IndexJob.id == job_id,
                    IndexJob.worker_id == worker_id,
                    IndexJob.status == "running",
                )
                .values(
                    status="queued",
                    phase="queued",
                    attempt=IndexJob.attempt - 1,
                    lease_expires_at=None,
                    worker_id=None,
                    updated_at=_now(),
                )
            )

    # -- control ----------------------------------------------------------------------
    def request_cancel(self, job_id: uuid.UUID) -> str:
        with session_scope(self._factory) as session:
            job = session.execute(
                select(IndexJob).where(IndexJob.id == job_id).with_for_update()
            ).scalar_one_or_none()
            if job is None:
                raise JobNotFoundError("job not found")
            if job.status == "queued":
                job.status = "cancelled"
                job.phase = "cancelled"
                job.cancel_requested = True
                job.finished_at = _now()
                job.error_category = "cancelled"
                job.error_code = "cancelled"
                job.error_message = "Cancelled before it started."
                return "cancelled"
            if job.status == "running":
                job.cancel_requested = True
                return "cancel_requested"
            raise JobNotCancellableError(f"job is {job.status}")

    # -- recovery ---------------------------------------------------------------------
    def recover_stale(self) -> dict[str, int]:
        """Recover jobs whose worker vanished and drop their orphaned staging revisions."""
        requeued = failed = 0
        with session_scope(self._factory) as session:
            stale = list(
                session.scalars(
                    select(IndexJob)
                    .where(IndexJob.status == "running", IndexJob.lease_expires_at < _now())
                    .with_for_update(skip_locked=True)
                )
            )
            for job in stale:
                if job.attempt >= job.max_attempts:
                    job.status = "failed"
                    job.phase = "failed"
                    job.finished_at = _now()
                    job.error_category = "worker_lost"
                    job.error_code = "worker_lost"
                    job.error_message = "The indexing worker stopped responding."
                    failed += 1
                else:
                    job.status = "queued"
                    job.phase = "queued"
                    job.worker_id = None
                    job.not_before = _now() + timedelta(seconds=15)
                    job.error_category = "worker_lost"
                    job.error_code = "worker_lost"
                    job.error_message = "Worker stopped responding; the job was re-queued."
                    requeued += 1
                job.lease_expires_at = None
        dropped = self.drop_orphan_staging()
        if requeued or failed or dropped:
            log.warning("jobs_recovered", requeued=requeued, failed=failed, staging_dropped=dropped)
        return {"requeued": requeued, "failed": failed, "staging_dropped": dropped}

    def drop_orphan_staging(self) -> int:
        """Delete staging/failed revisions left behind by crashed runs.

        A revision is only removed while holding its source's advisory lock, which every
        live indexing run (worker or CLI) holds for its whole duration - so an in-progress
        staging revision can never be removed from under it.
        """
        from groundediq.errors import IndexingInProgressError
        from groundediq.ingestion.indexer import delete_orphan_versions, source_lock

        with session_scope(self._factory) as session:
            candidates = session.execute(
                select(IndexRevision.id, IndexRevision.source_id).where(
                    IndexRevision.status.in_(("staging", "failed"))
                )
            ).all()
        by_source: dict[uuid.UUID, list[uuid.UUID]] = {}
        for rev_id, source_id in candidates:
            by_source.setdefault(source_id, []).append(rev_id)
        dropped = 0
        for source_id, revs in by_source.items():
            try:
                with source_lock(self._factory, source_id, purpose="cleanup"):
                    with session_scope(self._factory) as session:
                        result = session.execute(
                            delete(IndexRevision).where(
                                IndexRevision.id.in_(revs),
                                IndexRevision.status.in_(("staging", "failed")),
                            )
                        )
                        dropped += int(getattr(result, "rowcount", 0) or 0)
                    delete_orphan_versions(self._factory, source_id)
            except IndexingInProgressError:
                continue  # a live run owns this source; leave its staging revision alone
        return dropped
