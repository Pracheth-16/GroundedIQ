"""Composition root: wires settings, database, providers and services together.

The FastAPI app, the MCP server, the CLI and the tests all build the *same* services,
so behaviour is identical across interfaces. (The MCP server only uses the read-only
retrieval and catalog services.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from groundediq.catalog import CatalogService
from groundediq.config import Settings
from groundediq.db.session import create_db_engine, create_session_factory
from groundediq.embeddings.base import EmbeddingProvider
from groundediq.embeddings.factory import build_embedding_provider
from groundediq.generation.service import AnswerService
from groundediq.ingestion.github_fetch import FetchGuard, GitHubService
from groundediq.ingestion.indexer import Indexer
from groundediq.ingestion.jobs import JobQueue
from groundediq.ingestion.registration import GitHubRegistration
from groundediq.ingestion.worker import Worker
from groundediq.llm.base import LLMProvider
from groundediq.llm.registry import ProviderRegistry
from groundediq.maintenance import Maintenance
from groundediq.retrieval.service import RetrievalService


@dataclass
class AppServices:
    settings: Settings
    engine: Engine
    session_factory: sessionmaker[Session]
    embedder: EmbeddingProvider
    retrieval: RetrievalService
    catalog: CatalogService
    indexer: Indexer
    llm: LLMProvider | None
    answers: AnswerService | None
    providers: ProviderRegistry | None = None
    github: GitHubService | None = None
    jobs: JobQueue | None = None
    registration: GitHubRegistration | None = None
    maintenance: Maintenance | None = None
    workers: list[Worker] = field(default_factory=list)

    def new_worker(self) -> Worker:
        worker = Worker(
            self.session_factory, self.settings, self.indexer, maintenance=self.maintenance
        )
        self.workers.append(worker)
        return worker

    def close(self) -> None:
        for worker in self.workers:
            worker.stop()
        self.engine.dispose()


def build_services(
    settings: Settings,
    *,
    embedder: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
    with_llm: bool = True,
    fetch_guard: FetchGuard | None = None,
    provider_overrides: dict[str, LLMProvider] | None = None,
) -> AppServices:
    """Build all services. ``llm``/``provider_overrides``/``fetch_guard`` are test seams;
    production code passes only ``settings``."""
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    emb = embedder or build_embedding_provider(settings)
    if emb.dimensions != settings.embedding_dimensions:
        raise ValueError("embedding provider dimension does not match EMBEDDING_DIMENSIONS")
    retrieval = RetrievalService(factory, emb, settings)
    registry: ProviderRegistry | None = None
    provider: LLMProvider | None = None
    if with_llm or llm is not None:
        registry = ProviderRegistry(settings, default=llm, overrides=provider_overrides)
        # Startup validation: the *default* provider must be buildable (e.g. Grok as the
        # default without XAI_API_KEY is a configuration error, not a runtime surprise).
        from groundediq.errors import ConfigurationError, ProviderNotConfiguredError

        try:
            provider = registry.default
        except ProviderNotConfiguredError as exc:
            raise ConfigurationError(str(exc), public_message=exc.public_message) from exc
    answers = AnswerService(retrieval, provider, settings) if provider is not None else None
    github = GitHubService(settings, factory, guard=fetch_guard)
    jobs = JobQueue(factory, settings)
    maintenance = Maintenance(factory, settings, github)
    return AppServices(
        settings=settings,
        engine=engine,
        session_factory=factory,
        embedder=emb,
        retrieval=retrieval,
        catalog=CatalogService(factory),
        indexer=Indexer(factory, emb, settings, github=github),
        llm=provider,
        answers=answers,
        providers=registry,
        github=github,
        jobs=jobs,
        registration=GitHubRegistration(factory, settings, github, jobs),
        maintenance=maintenance,
    )
