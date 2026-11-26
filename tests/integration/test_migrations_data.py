"""Migrations 0002/0003 against real data: IDs preserved, backfill correct, guarded downgrade."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from groundediq.db.session import session_scope
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration


def _cfg(url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def _ids(services: Any) -> tuple[set[str], set[str]]:
    with session_scope(services.session_factory) as s:
        docs = {str(r[0]) for r in s.execute(text("SELECT id FROM documents"))}
        chunks = {str(r[0]) for r in s.execute(text("SELECT id FROM chunks"))}
    return docs, chunks


def test_upgrade_from_0001_preserves_ids_and_backfills_revisions(indexed: Any) -> None:
    url = indexed.settings.database_url
    docs_before, chunks_before = _ids(indexed)
    hits_before = [
        r.chunk_id for r in indexed.retrieval.search("coordinator gRPC port", top_k=3).results
    ]
    indexed.engine.dispose()

    command.downgrade(_cfg(url), "0001")  # all data is published -> nothing to lose
    with session_scope(indexed.session_factory) as s:
        cols = {
            r[0]
            for r in s.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name='documents'"
                )
            )
        }
        assert "logical_id" not in cols
        assert s.execute(text("SELECT count(*) FROM documents")).scalar_one() == len(docs_before)
    indexed.engine.dispose()

    command.upgrade(_cfg(url), "head")
    docs_after, chunks_after = _ids(indexed)
    assert docs_after == docs_before and chunks_after == chunks_before
    with session_scope(indexed.session_factory) as s:
        row = s.execute(
            text(
                "SELECT s.published_revision_id, r.status, r.stats ->> 'backfilled' "
                "FROM sources s JOIN index_revisions r ON r.id = s.published_revision_id"
            )
        ).one()
        assert row[1] == "published" and row[2] == "true"
        linked = s.execute(
            text("SELECT count(*) FROM revision_documents WHERE revision_id = :r"), {"r": row[0]}
        ).scalar_one()
        assert linked == len(docs_before)
        assert (
            s.execute(text("SELECT count(*) FROM documents WHERE logical_id <> id")).scalar_one()
            == 0
        )
    indexed.retrieval._pgvector_ok = False
    hits_after = [
        r.chunk_id for r in indexed.retrieval.search("coordinator gRPC port", top_k=3).results
    ]
    assert hits_after == hits_before


def test_destructive_downgrade_requires_explicit_opt_in(
    indexed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = indexed.settings.database_url
    with session_scope(indexed.session_factory) as s:
        rev = uuid.uuid4()
        s.execute(
            text(
                "INSERT INTO index_revisions "
                "(id, source_id, status, config_hash, stats, created_at) "
                "VALUES (:id, :sid, 'staging', 'x', '{}', now())"
            ),
            {"id": rev, "sid": indexed.test_source_id},
        )
        s.execute(
            text(
                "INSERT INTO documents (id, logical_id, source_id, relative_path, headings, "
                "content_hash, index_config_hash, size_bytes, chunk_count, last_indexed_at, "
                "created_at, updated_at) "
                "VALUES (:id, :id, :sid, 'extra.md', '[]', 'h', 'c', 1, 0, now(), now(), now())"
            ),
            {"id": uuid.uuid4(), "sid": indexed.test_source_id},
        )
    indexed.engine.dispose()
    monkeypatch.delenv("GKB_ALLOW_DESTRUCTIVE_DOWNGRADE", raising=False)
    with pytest.raises(RuntimeError, match="GKB_ALLOW_DESTRUCTIVE_DOWNGRADE"):
        command.downgrade(_cfg(url), "0002")
    monkeypatch.setenv("GKB_ALLOW_DESTRUCTIVE_DOWNGRADE", "1")
    command.downgrade(_cfg(url), "0002")
    command.upgrade(_cfg(url), "head")
