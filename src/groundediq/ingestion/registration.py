"""User-initiated GitHub source registration and refresh (HTTP API only, never MCP)."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.db.models import Source
from groundediq.db.session import session_scope
from groundediq.errors import ForbiddenOperationError, SourceNotFoundError
from groundediq.ids import NAMESPACE
from groundediq.ingestion.github import (
    GitHubRepo,
    parse_github_url,
    validate_requested_ref,
    validate_subdirectory,
)
from groundediq.ingestion.github_fetch import GitHubService
from groundediq.ingestion.jobs import JobQueue
from groundediq.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class RegistrationResult:
    source_id: str
    job_id: str
    source_created: bool
    job_created: bool
    repository: str
    repo_identity: str
    requested_ref: str | None
    subdirectory: str | None
    access_policy: str
    resolved_commit_sha: str
    validation_state: str


def generated_name(repo: GitHubRepo, subdirectory: str | None, ref: str | None) -> str:
    key = f"{repo.identity}|{subdirectory or ''}|{ref or ''}"
    suffix = hashlib.sha256(key.encode()).hexdigest()[:8]
    base = re.sub(r"[^a-z0-9_-]+", "-", f"gh-{repo.owner}-{repo.repo}".lower()).strip("-")
    return f"{base[:54]}-{suffix}"


class GitHubRegistration:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        github: GitHubService,
        queue: JobQueue,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._github = github
        self._queue = queue

    def _find(
        self, session: Session, repo: GitHubRepo, sub: str | None, ref: str | None
    ) -> Source | None:
        return session.scalars(
            select(Source).where(
                Source.origin == "api",
                Source.repo_identity == repo.identity,
                func.coalesce(Source.subdirectory, "") == (sub or ""),
                func.coalesce(Source.git_ref, "") == (ref or ""),
            )
        ).first()

    def register(
        self, repository_url: str, ref: str | None, subdirectory: str | None
    ) -> RegistrationResult:
        repo = parse_github_url(repository_url)
        requested_ref = validate_requested_ref(ref)
        sub = validate_subdirectory(subdirectory)
        # Policy, network-security preconditions and reachability are verified *before*
        # anything is stored; the worker re-verifies all of them before every fetch.
        policy, resolved = self._github.check_access(repo, requested_ref)

        source_created = False
        with session_scope(self._factory) as session:
            existing = self._find(session, repo, sub, requested_ref)
            if existing is not None:
                source_id = existing.id
                existing.access_policy = policy
                existing.validation_state = "valid"
                existing.validation_error_code = None
                existing.enabled = True
        if existing is None:
            source_id = uuid.uuid5(
                NAMESPACE, f"github:{repo.identity}:{sub or ''}:{requested_ref or ''}"
            )
            try:
                with session_scope(self._factory) as session:
                    session.add(
                        Source(
                            id=source_id,
                            source_type="github",
                            origin="api",
                            name=generated_name(repo, sub, requested_ref),
                            location=repo.url,
                            repo_url=repo.url,
                            repo_identity=repo.identity,
                            git_ref=requested_ref,
                            subdirectory=sub,
                            access_policy=policy,
                            validation_state="valid",
                            enabled=True,
                        )
                    )
                source_created = True
            except IntegrityError:
                with session_scope(self._factory) as session:  # concurrent duplicate request
                    found = self._find(session, repo, sub, requested_ref)
                    if found is None:
                        raise
                    source_id = found.id
        job_id, job_created = self._queue.enqueue(source_id, requested_ref)
        log.info(
            "github_source_registered",
            source_id=str(source_id),
            repository=repo.identity,
            policy=policy,
            source_created=source_created,
            job_created=job_created,
        )
        return RegistrationResult(
            source_id=str(source_id),
            job_id=str(job_id),
            source_created=source_created,
            job_created=job_created,
            repository=repo.url,
            repo_identity=repo.identity,
            requested_ref=requested_ref,
            subdirectory=sub,
            access_policy=policy,
            resolved_commit_sha=resolved.sha,
            validation_state="valid",
        )

    def refresh(self, source_id: uuid.UUID) -> tuple[str, bool]:
        with session_scope(self._factory) as session:
            source = session.get(Source, source_id)
            if source is None:
                raise SourceNotFoundError("source not found")
            if source.origin != "api" or source.source_type != "github":
                raise ForbiddenOperationError(
                    "config source refresh",
                    code="source_not_refreshable",
                    public_message="Only API-registered GitHub sources can be refreshed here.",
                )
            ref = source.git_ref
        job_id, created = self._queue.enqueue(source_id, ref)
        return str(job_id), created
