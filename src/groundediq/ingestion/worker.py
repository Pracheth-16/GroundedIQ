"""Background indexing worker.

Runs in the API process (INDEX_WORKER_MODE=inprocess, default) or standalone
(``groundediq worker``). Each job runs under a lease renewed by a heartbeat thread; the
indexer checks a cancellation callback between files. Graceful shutdown puts the current
job back in the queue without consuming an attempt.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import Source
from groundediq.db.session import session_scope
from groundediq.errors import (
    DatabaseUnavailableError,
    EmbeddingError,
    GroundedIQError,
    IndexingInProgressError,
    JobCancelledError,
    SourceNotFoundError,
)
from groundediq.ingestion.indexer import Indexer, IndexReport
from groundediq.ingestion.jobs import ClaimedJob, JobQueue
from groundediq.logging_setup import get_logger

log = get_logger(__name__)

POLICY_CODES = {
    "github_sources_disabled",
    "github_repository_not_allowed",
    "repository_not_found_or_private",
    "repository_access_denied",
}
VALIDATION_CODES = {"invalid_repository_url", "invalid_ref", "unsafe_subdirectory"}
LIMIT_CODES = {
    "repository_too_large",
    "too_many_files",
    "source_too_large",
    "resource_limit_exceeded",
}
RETRYABLE_CODES = {"repository_unreachable", "database_unavailable", "indexing_in_progress"}


def is_retryable(code: str | None) -> bool:
    """Transient infrastructure failures that a later attempt can fix."""
    return code is not None and (code in RETRYABLE_CODES or code.startswith("embedding"))


def classify(code: str | None) -> str:
    if code is None:
        return "internal"
    if code in POLICY_CODES:
        return "policy"
    if code in VALIDATION_CODES:
        return "validation"
    if code in LIMIT_CODES:
        return "limit_exceeded"
    if code == "storage_insufficient":
        return "storage"
    if code == "github_fetch_blocked":
        return "security"
    if code in ("git_ref_not_found", "subdirectory_not_found", "git_command_failed"):
        return "git"
    if code == "repository_unreachable":
        return "network"
    if code.startswith("embedding"):
        return "embedding"
    if code == "database_unavailable":
        return "database"
    return "scan"


@dataclass
class _RunState:
    cancel: threading.Event
    lost_lease: threading.Event


class Worker:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        indexer: Indexer,
        *,
        maintenance: Any | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._indexer = indexer
        self._queue = JobQueue(session_factory, settings)
        self._maintenance = maintenance
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sweep = 0.0

    # -- lifecycle --------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self.run_forever, name="gkb-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def request_stop(self) -> None:
        """Ask the loop to stop; a running job is released back to the queue."""
        self._stop.set()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def run_forever(self) -> None:
        log.info("worker_started", worker_id=self.worker_id)
        while not self._stop.is_set():
            try:
                processed = self.run_once()
                self._maybe_sweep()
            except DatabaseUnavailableError:
                log.warning("worker_database_unavailable")
                processed = False
            except Exception as exc:  # keep the worker alive; the error is logged
                log.error("worker_loop_error", error=type(exc).__name__, exc_info=exc)
                processed = False
            if not processed:
                self._stop.wait(self._settings.index_worker_poll_seconds)
        log.info("worker_stopped", worker_id=self.worker_id)

    def _maybe_sweep(self) -> None:
        if self._maintenance is None:
            return
        now = time.monotonic()
        if now - self._last_sweep < self._settings.storage_sweep_interval_seconds:
            return
        self._last_sweep = now
        try:
            self._maintenance.sweep(apply=True)
        except GroundedIQError as exc:
            log.warning("sweep_failed", code=exc.code)

    # -- one job ----------------------------------------------------------------------
    def run_once(self) -> bool:
        self._queue.recover_stale()
        job = self._queue.claim(self.worker_id)
        if job is None:
            return False
        self._execute(job)
        return True

    def _execute(self, job: ClaimedJob) -> None:
        state = _RunState(cancel=threading.Event(), lost_lease=threading.Event())
        beat = threading.Thread(target=self._heartbeat, args=(job, state), daemon=True)
        beat.start()
        last_progress: list[Any] = [0.0, ""]
        last_cancel_check = [0.0]

        def progress(phase: str, data: dict[str, Any]) -> None:
            now = time.monotonic()
            if phase != last_progress[1] or now - float(last_progress[0]) >= 1.0:
                last_progress[0], last_progress[1] = now, phase
                self._queue.update_progress(job.id, phase, data)

        def should_cancel() -> bool:
            if self._stop.is_set() or state.lost_lease.is_set() or state.cancel.is_set():
                return True
            now = time.monotonic()
            if now - last_cancel_check[0] >= 1.0:
                last_cancel_check[0] = now
                if self._queue.cancel_requested(job.id):
                    state.cancel.set()
            return state.cancel.is_set()

        try:
            report = self._indexer.index_source(
                job.source_id, job_id=job.id, progress=progress, should_cancel=should_cancel
            )
            self._finish_from_report(job, report)
        except JobCancelledError:
            if self._stop.is_set() and not state.cancel.is_set():
                self._queue.release_for_shutdown(job.id, self.worker_id)
                log.info("job_released_for_shutdown", job_id=str(job.id))
            elif state.lost_lease.is_set():
                log.warning("job_lease_lost", job_id=str(job.id))
            else:
                self._queue.finish(
                    job.id, self.worker_id, status="cancelled", category="cancelled",
                    code="cancelled", message="Cancelled by request.",
                )  # fmt: skip
        except SourceNotFoundError:
            pass  # purged while queued/running: the job row went with it
        except (IndexingInProgressError, DatabaseUnavailableError) as exc:
            self._fail_or_retry(job, exc.code, exc.public_message)
        except EmbeddingError as exc:
            self._fail_or_retry(job, exc.code, exc.public_message)
        except GroundedIQError as exc:
            self._queue.finish(
                job.id, self.worker_id, status="failed", category=classify(exc.code),
                code=exc.code, message=exc.public_message,
            )  # fmt: skip
        except Exception as exc:
            log.error("job_crashed", job_id=str(job.id), error=type(exc).__name__, exc_info=exc)
            self._queue.finish(
                job.id, self.worker_id, status="failed", category="internal",
                code="internal_error", message="An internal error occurred while indexing.",
            )  # fmt: skip
        finally:
            state.cancel.set()
            beat.join(timeout=5)

    def _heartbeat(self, job: ClaimedJob, state: _RunState) -> None:
        interval = max(2.0, self._settings.index_job_lease_seconds / 4)
        while not state.cancel.wait(interval):
            try:
                if not self._queue.heartbeat(job.id, self.worker_id):
                    state.lost_lease.set()
                    return
            except GroundedIQError:
                continue

    def _fail_or_retry(self, job: ClaimedJob, code: str, message: str) -> None:
        if is_retryable(code) and job.attempt < job.max_attempts:
            self._queue.retry_later(job.id, self.worker_id, job.attempt, code=code, message=message)
            return
        self._queue.finish(
            job.id,
            self.worker_id,
            status="failed",
            category=classify(code),
            code=code,
            message=message,
        )

    def _finish_from_report(self, job: ClaimedJob, report: IndexReport) -> None:
        progress = {
            k: getattr(report, k)
            for k in (
                "discovered", "unchanged", "added", "changed", "deleted", "failed",
                "chunks_written", "chunks_reused",
            )
        }  # fmt: skip
        progress["files_total"] = report.discovered
        progress["files_done"] = report.discovered
        if report.status == "failed":
            code = report.error_code or "source_scan_failed"
            category = classify(code)
            self._set_validation(job.source_id, category, code)
            if is_retryable(code) and job.attempt < job.max_attempts:
                self._queue.retry_later(
                    job.id, self.worker_id, job.attempt, code=code,
                    message=report.error_message or "Temporary failure; retrying.",
                )  # fmt: skip
                return
            self._queue.finish(
                job.id, self.worker_id, status="failed", category=category, code=code,
                message=report.error_message, commit=report.revision, progress=progress,
            )  # fmt: skip
            return
        self._set_validation(job.source_id, "ok", None)
        transient = sorted({c for c in report.failure_codes.values() if is_retryable(c)})
        if transient and job.attempt < job.max_attempts:
            # What could be indexed is already published (failed files keep their previous
            # version); retry so the remaining files are picked up. Unchanged files are
            # linked, so the retry only re-processes the failures.
            self._queue.retry_later(
                job.id, self.worker_id, job.attempt, code=transient[0],
                message=f"{report.failed} file(s) failed temporarily; retrying.",
            )  # fmt: skip
            return
        self._queue.finish(
            job.id, self.worker_id, status="succeeded", commit=report.revision,
            revision_id=report.revision_id, progress=progress,
            message=None if report.failed == 0 else f"{report.failed} file(s) were not indexed.",
            code=None if report.failed == 0 else "partial",
            category=None if report.failed == 0 else "partial",
        )  # fmt: skip

    def _set_validation(self, source_id: uuid.UUID, category: str, code: str | None) -> None:
        state = {"ok": "valid", "policy": "denied", "validation": "invalid"}.get(category)
        if state is None:
            return
        # A failed *refresh* never invalidates the last known-good index: the validation
        # state only flips to denied/invalid for a source that has nothing published.
        stmt = update(Source).where(Source.id == source_id, Source.origin == "api")
        if state != "valid":
            stmt = stmt.where(Source.published_revision_id.is_(None))
        with session_scope(self._factory) as session:
            session.execute(stmt.values(validation_state=state, validation_error_code=code))
