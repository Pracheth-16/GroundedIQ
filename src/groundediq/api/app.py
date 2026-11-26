"""FastAPI application factory."""

from __future__ import annotations

import hmac
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from groundediq import __version__
from groundediq.api.middleware import RequestContextMiddleware
from groundediq.api.schemas import (
    AskRequest,
    AskResponse,
    CancelResponse,
    ChunkResult,
    DocumentDetailOut,
    DocumentOut,
    ErrorResponse,
    GitHubInfo,
    GitHubSourceRequest,
    GitHubSourceResponse,
    IndexReportOut,
    InfoResponse,
    JobOut,
    ProviderOut,
    PurgeResponse,
    RefreshResponse,
    SearchRequest,
    SearchResponse,
    SourceOut,
)
from groundediq.config import Settings, get_settings
from groundediq.db.session import session_scope
from groundediq.errors import (
    ConfigurationError,
    ForbiddenOperationError,
    GroundedIQError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from groundediq.logging_setup import configure_logging, get_logger
from groundediq.retrieval.service import parse_version, pgvector_version
from groundediq.services import AppServices, build_services

log = get_logger(__name__)


def _request_id(request: Request) -> str | None:
    rid = request.scope.get("state", {}).get("request_id")
    return str(rid) if rid else None


CLIENT_HEADER = "X-GroundedIQ-Client"
_CLIENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _error(
    request: Request,
    status: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {"code": code, "message": message, "request_id": _request_id(request)}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


def require_client_header(
    x_groundediq_client: Annotated[str | None, Header()] = None,
) -> None:
    """Mutating endpoints require a custom header. Browsers must send a CORS preflight for
    it, which disallowed origins fail. This is CSRF hardening, NOT authentication."""
    if not x_groundediq_client or not _CLIENT_RE.match(x_groundediq_client):
        raise ForbiddenOperationError(
            "missing client header",
            code="client_header_required",
            public_message=f"This endpoint requires the {CLIENT_HEADER} request header.",
        )


def _require[T](value: T | None, name: str) -> T:
    if value is None:
        raise ConfigurationError(f"{name} service not configured")
    return value


def _get_services(request: Request) -> AppServices:
    return request.app.state.services  # type: ignore[no-any-return]


# Module-level so FastAPI can resolve the (string) annotation under PEP 563.
Svc = Annotated[AppServices, Depends(_get_services)]


def create_app(services: AppServices | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (services.settings if services else get_settings())
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = services is None
        # Startup validation: building providers fails fast on bad configuration,
        # e.g. LLM_PROVIDER=grok without XAI_API_KEY.
        app.state.services = services or build_services(settings)
        svc: AppServices = app.state.services
        if settings.uses_legacy_llm_provider:
            log.warning(
                "llm_provider_deprecated", hint="rename LLM_PROVIDER to DEFAULT_LLM_PROVIDER"
            )
        worker = None
        if settings.index_worker_mode == "inprocess":
            worker = svc.new_worker()
            worker.start()
        log.info(
            "api_started",
            default_llm_provider=settings.effective_default_llm_provider,
            embedding_model=svc.embedder.model_id,
            retrieval_mode=settings.retrieval_mode,
            github_ingestion=settings.github_ingestion_enabled,
            worker_mode=settings.index_worker_mode,
        )
        try:
            yield
        finally:
            if worker is not None:
                worker.stop()
                svc.workers.remove(worker)
            if owned:
                svc.close()

    app = FastAPI(
        title="GroundedIQ API",
        version=__version__,
        description="Grounded knowledge base: retrieval, cited answers, and source browsing.",
        lifespan=lifespan,
        responses={
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID", "Authorization", CLIENT_HEADER],
        expose_headers=["X-Request-ID"],
    )
    # Host-header allowlist: blocks DNS-rebinding attacks against the local API.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(
        RequestContextMiddleware,
        max_body_bytes=settings.max_request_bytes,
        timeout_seconds=settings.request_timeout_seconds,
    )

    # --- error handling (never leak stack traces or secrets) -----------------------------
    @app.exception_handler(GroundedIQError)
    async def _app_error(request: Request, exc: GroundedIQError) -> JSONResponse:
        level = "warning" if exc.status_code < 500 else "error"
        getattr(log, level)("request_failed", code=exc.code, detail=str(exc))
        return _error(request, exc.status_code, exc.code, exc.public_message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Echo locations and messages only, not the submitted input values.
        details = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', []))}: {err.get('msg', '')}"
            for err in exc.errors()
        )
        return _error(request, 422, "validation_error", details[:1000] or "Invalid request.")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        return _error(request, exc.status_code, "http_error", message)

    @app.exception_handler(OperationalError)
    async def _db_unavailable(request: Request, exc: OperationalError) -> JSONResponse:
        log.error("database_unavailable", error=type(exc).__name__)
        return _error(request, 503, "database_unavailable", "The database is unavailable.")

    @app.exception_handler(SQLAlchemyError)
    async def _db_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        log.error("database_error", error=type(exc).__name__)
        return _error(request, 500, "database_error", "A database error occurred.")

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled_exception", error=type(exc).__name__, exc_info=exc)
        return _error(request, 500, "internal_error", "An internal error occurred.")

    # --- health ----------------------------------------------------------------------
    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        """Liveness: the process is up. Does not touch the database."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["health"])
    def ready(services: Svc) -> JSONResponse:
        """Readiness: database reachable, schema present, embedding config consistent."""
        checks: dict[str, Any] = {}
        ok = True
        try:
            with session_scope(services.session_factory) as session:
                session.execute(text("SELECT 1"))
            status = services.catalog.index_status()
            checks["database"] = "ok"
            dims_ok = status.vector_dimensions == services.embedder.dimensions
            checks["vector_dimensions"] = {
                "database": status.vector_dimensions,
                "configured": services.embedder.dimensions,
                "ok": dims_ok,
            }
            foreign = {
                m: n for m, n in status.chunks_by_model.items() if m != services.embedder.model_id
            }
            checks["index"] = {
                "chunks_current_model": status.chunks_by_model.get(services.embedder.model_id, 0),
                "chunks_other_models": foreign,
                "documents": status.documents,
                "reindex_required": bool(foreign),
            }
            with session_scope(services.session_factory) as session:
                version = pgvector_version(session)
            vec_ok = version is not None and parse_version(version) >= (0, 8, 0)
            checks["pgvector"] = {"version": version, "required": ">=0.8.0", "ok": vec_ok}
            ok = dims_ok and not foreign and vec_ok
        except GroundedIQError as exc:
            checks["database"] = exc.public_message
            ok = False
        except SQLAlchemyError as exc:
            checks["database"] = f"error ({type(exc).__name__})"
            ok = False
        checks["worker"] = {
            "mode": settings.index_worker_mode,
            "running": any(w.running for w in services.workers),
        }
        if services.llm is not None:
            health = services.llm.health()
            # Informational: retrieval still works when the LLM is down.
            checks["llm"] = {
                "provider": services.llm.name,
                "ok": health.ok,
                "detail": health.detail,
            }
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ready" if ok else "not_ready", "checks": checks},
        )

    # --- info ------------------------------------------------------------------------
    @app.get("/api/info", response_model=InfoResponse, tags=["info"])
    def info(services: Svc) -> InfoResponse:
        llm = services.llm
        providers = services.providers.describe() if services.providers else []
        return InfoResponse(
            default_llm_provider=settings.effective_default_llm_provider,
            llm_providers=[ProviderOut.model_validate(p) for p in providers],
            github=GitHubInfo(
                enabled=settings.github_ingestion_enabled,
                public_repositories_allowed=settings.allow_public_github_sources,
                allowlisted_repositories=len(settings.allowed_github_repositories),
                client_header=CLIENT_HEADER,
            ),
            index_worker_mode=settings.index_worker_mode,
            app_env=settings.app_env,
            version=__version__,
            llm_provider=llm.name if llm else "none",
            llm_model=llm.model if llm else "",
            llm_is_remote=bool(llm and llm.is_remote),
            embedding_provider=settings.embedding_provider,
            embedding_model=services.embedder.model_id,
            retrieval_mode=settings.retrieval_mode,
            hybrid_enabled=settings.hybrid_enabled,
            default_top_k=settings.retrieval_top_k,
            max_top_k=settings.retrieval_max_top_k,
            min_score=settings.retrieval_min_score,
        )

    # --- retrieval & answers ---------------------------------------------------------
    @app.post("/api/search", response_model=SearchResponse, tags=["retrieval"])
    def search(body: SearchRequest, services: Svc) -> SearchResponse:
        result = services.retrieval.search(
            body.query, top_k=body.top_k, source_id=body.source_id, mode=body.mode
        )
        return SearchResponse(
            query=result.query,
            mode=result.mode,
            embedding_model=result.embedding_model,
            min_score=settings.retrieval_min_score,
            results=[ChunkResult.model_validate(r) for r in result.results],
            source_id=result.source_id,
            index_commit_sha=result.index_commit_sha,
        )

    @app.post("/api/ask", response_model=AskResponse, tags=["retrieval"])
    def ask(body: AskRequest, services: Svc) -> AskResponse:
        if services.answers is None or services.providers is None:
            raise ConfigurationError("answer service not configured")
        # Resolve the provider first: an unconfigured choice fails before any retrieval
        # or data transfer, and never falls back to a different provider.
        provider = (
            services.providers.get(body.llm_provider)
            if body.llm_provider is not None
            else services.answers.default_llm
        )
        try:
            result = services.answers.answer(
                body.question,
                top_k=body.top_k,
                source_id=body.source_id,
                mode=body.mode,
                llm=provider,
                requested_provider=body.llm_provider,
            )
        except (ProviderUnavailableError, ProviderResponseError) as exc:
            exc.details = {**(exc.details or {}), "provider": provider.name}
            raise
        log.info(
            "ask_completed",
            provider=result.provider,
            llm_called=result.llm_called,
            abstained=result.insufficient_evidence,
            scoped=body.source_id is not None,
        )
        return AskResponse.model_validate(result.as_dict())

    # --- sources ---------------------------------------------------------------------
    @app.get("/api/sources", response_model=list[SourceOut], tags=["sources"])
    def list_sources(services: Svc) -> list[SourceOut]:
        return [SourceOut.model_validate(s) for s in services.catalog.list_sources()]

    @app.get("/api/sources/{source_id}", response_model=SourceOut, tags=["sources"])
    def get_source(source_id: uuid.UUID, services: Svc) -> SourceOut:
        return SourceOut.model_validate(services.catalog.get_source(source_id))

    @app.get(
        "/api/sources/{source_id}/documents", response_model=list[DocumentOut], tags=["sources"]
    )
    def list_documents(source_id: uuid.UUID, services: Svc) -> list[DocumentOut]:
        return [DocumentOut.model_validate(d) for d in services.catalog.list_documents(source_id)]

    @app.get(
        "/api/sources/{source_id}/documents/{document_id}",
        response_model=DocumentDetailOut,
        tags=["sources"],
    )
    def get_document(
        source_id: uuid.UUID, document_id: uuid.UUID, services: Svc
    ) -> DocumentDetailOut:
        detail = services.catalog.get_document(document_id, source_id=source_id)
        return DocumentDetailOut.model_validate(detail)

    # --- GitHub sources & jobs (mutating endpoints need the client header) ------------------
    client_header = Depends(require_client_header)

    @app.post(
        "/api/sources/github",
        response_model=GitHubSourceResponse,
        status_code=202,
        tags=["sources"],
        dependencies=[client_header],
        responses={200: {"model": GitHubSourceResponse}, 403: {"model": ErrorResponse}},
    )
    def add_github_source(
        body: GitHubSourceRequest, response: Response, services: Svc
    ) -> GitHubSourceResponse:
        """Validate a GitHub repository against policy and queue an indexing job.

        Returns 202 with a new job, or 200 with the existing active job for the same
        repository/ref/subdirectory (idempotent). Indexing runs asynchronously.
        """
        registration = _require(services.registration, "registration")
        result = registration.register(body.repository_url, body.ref, body.subdirectory)
        job = services.catalog.get_job(uuid.UUID(result.job_id))
        response.status_code = 202 if result.job_created else 200
        response.headers["Location"] = f"/api/sources/{result.source_id}"
        return GitHubSourceResponse(
            source_id=result.source_id,
            job_id=result.job_id,
            source_created=result.source_created,
            job_created=result.job_created,
            repository=result.repository,
            repo_identity=result.repo_identity,
            requested_ref=result.requested_ref,
            subdirectory=result.subdirectory,
            access_policy=result.access_policy,
            validation_state=result.validation_state,
            resolved_commit_sha=result.resolved_commit_sha,
            job_status=job.status,
        )

    @app.post(
        "/api/sources/{source_id}/refresh",
        response_model=RefreshResponse,
        status_code=202,
        tags=["sources"],
        dependencies=[client_header],
    )
    def refresh_source(source_id: uuid.UUID, response: Response, services: Svc) -> RefreshResponse:
        registration = _require(services.registration, "registration")
        job_id, created = registration.refresh(source_id)
        response.status_code = 202 if created else 200
        return RefreshResponse(source_id=str(source_id), job_id=job_id, job_created=created)

    @app.delete(
        "/api/sources/{source_id}",
        response_model=PurgeResponse,
        tags=["sources"],
        dependencies=[client_header],
    )
    def purge_source(source_id: uuid.UUID, services: Svc) -> PurgeResponse:
        """Delete an API-registered source, its revisions, documents, chunks and jobs, and
        its Git cache if no other source uses the same repository."""
        maintenance = _require(services.maintenance, "maintenance")
        return PurgeResponse.model_validate(maintenance.purge_source(source_id))

    @app.get("/api/sources/{source_id}/jobs", response_model=list[JobOut], tags=["jobs"])
    def list_jobs(source_id: uuid.UUID, services: Svc) -> list[JobOut]:
        return [JobOut.model_validate(j) for j in services.catalog.list_jobs(source_id)]

    @app.get("/api/jobs/{job_id}", response_model=JobOut, tags=["jobs"])
    def get_job(job_id: uuid.UUID, services: Svc) -> JobOut:
        return JobOut.model_validate(services.catalog.get_job(job_id))

    @app.post(
        "/api/jobs/{job_id}/cancel",
        response_model=CancelResponse,
        status_code=202,
        tags=["jobs"],
        dependencies=[client_header],
    )
    def cancel_job(job_id: uuid.UUID, services: Svc) -> CancelResponse:
        jobs = _require(services.jobs, "jobs")
        return CancelResponse(job_id=str(job_id), status=jobs.request_cancel(job_id))

    # --- admin (disabled unless ENABLE_ADMIN_API=true + ADMIN_API_TOKEN) ------------------
    if settings.enable_admin_api:

        def require_admin(authorization: Annotated[str | None, Header()] = None) -> None:
            expected = (
                settings.admin_api_token.get_secret_value() if settings.admin_api_token else ""
            )
            supplied = (authorization or "").removeprefix("Bearer ").strip()
            if not expected or not hmac.compare_digest(supplied.encode(), expected.encode()):
                raise StarletteHTTPException(status_code=401, detail="Invalid admin token.")

        @app.post(
            "/api/admin/sources/{source_id}/index",
            response_model=IndexReportOut,
            tags=["admin"],
            dependencies=[Depends(require_admin)],
        )
        def index_source(source_id: uuid.UUID, services: Svc) -> IndexReportOut:
            """Re-index one *configured* source by ID. Never accepts paths or URLs."""
            services.catalog.get_source(source_id)  # 404 for unknown IDs
            report = services.indexer.index_source(source_id)
            return IndexReportOut.model_validate(report.as_dict())

    return app


def run() -> None:
    """Console entry point: ``groundediq-api``."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "groundediq.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,
        proxy_headers=False,
        access_log=False,  # RequestContextMiddleware logs path + status without query strings
    )
