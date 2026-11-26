"""Shared fixtures.

Unit tests need nothing external. Tests marked ``integration``/``mcp`` need a PostgreSQL
database with the pgvector extension available, given by TEST_DATABASE_URL, e.g.

    TEST_DATABASE_URL=postgresql+psycopg://gkb:gkb_dev_password@localhost:5432/gkb_test

WARNING: the integration fixtures DROP and recreate the ``public`` schema of that
database. Never point TEST_DATABASE_URL at a database you care about.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from groundediq.config import Settings
from groundediq.embeddings.hashing import HashingEmbeddingProvider
from groundediq.llm.mock import MockLLMProvider

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_DOCS = REPO_ROOT / "seed_docs"


def _test_database_url() -> str | None:
    """TEST_DATABASE_URL from the environment, else from the repo's .env file."""
    if os.environ.get("TEST_DATABASE_URL"):
        return os.environ["TEST_DATABASE_URL"]
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.startswith("TEST_DATABASE_URL="):
                return line.split("=", 1)[1].strip() or None
    return None


TEST_DATABASE_URL = _test_database_url()


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "app_env": "test",
        "database_url": TEST_DATABASE_URL or "postgresql+psycopg://invalid@localhost:1/none",
        "llm_provider": "mock",
        "embedding_provider": "hash",
        "embedding_dimensions": 384,
        "retrieval_min_score": 0.2,
        "log_format": "console",
        "log_level": "WARNING",
        "allowed_source_roots": [str(SEED_DOCS)],
        "allowed_git_repositories": [],
        "xai_api_key": None,
        # Starlette's TestClient sends Host: testserver.
        "allowed_hosts": ["localhost", "127.0.0.1", "[::1]", "testserver"],
        # Tests drive the worker explicitly (deterministic); no background thread.
        "index_worker_mode": "off",
        "gkb_min_free_bytes": 0,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


@pytest.fixture
def settings_factory() -> Callable[..., Settings]:
    return make_settings


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A writable copy of the seed corpus inside an approved root."""
    root = tmp_path / "corpus"
    shutil.copytree(SEED_DOCS, root)
    return root


# --- database fixtures ------------------------------------------------------------------
def _require_db() -> str:
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL not set (PostgreSQL + pgvector required)")
    return TEST_DATABASE_URL


@pytest.fixture
def db_url() -> Iterator[str]:
    """Fresh, migrated schema for each test."""
    url = _require_db()
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text

    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    engine.dispose()
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")
    yield url


@pytest.fixture
def services_factory(db_url: str) -> Iterator[Callable[..., Any]]:
    from groundediq.services import build_services

    created: list[Any] = []

    def factory(settings: Settings | None = None, llm: Any = None, **overrides: Any) -> Any:
        s = settings or make_settings(database_url=db_url, **overrides)
        svc = build_services(
            s,
            embedder=HashingEmbeddingProvider(s.embedding_dimensions),
            llm=llm if llm is not None else MockLLMProvider(),
        )
        created.append(svc)
        return svc

    yield factory
    for svc in created:
        svc.close()


def register_local_source(services: Any, name: str, path: Path) -> Any:
    """Insert a local source row pointing at ``path`` (must be in allowed roots)."""
    from groundediq.db.session import session_scope
    from groundediq.ingestion.sources import SourceConfig, sync_sources

    cfg = SourceConfig(name=name, type="local", location=str(path))
    with session_scope(services.session_factory) as session:
        sync_sources(session, [cfg])
    return cfg.id


@pytest.fixture
def indexed(services_factory: Callable[..., Any], corpus: Path) -> Any:
    """Services with the seed corpus copy indexed as source 'seed-docs'."""
    services = services_factory(allowed_source_roots=[str(corpus.parent)])
    source_id = register_local_source(services, "seed-docs", corpus)
    report = services.indexer.index_source(source_id)
    assert report.status == "success", report
    services.test_source_id = source_id
    services.test_corpus = corpus
    return services


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's shell/.env from leaking into tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    from groundediq.config import get_settings

    get_settings.cache_clear()
