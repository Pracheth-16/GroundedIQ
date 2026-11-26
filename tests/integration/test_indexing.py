from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, inspect, select, text

from groundediq.db.models import Chunk, Document, Source
from groundediq.db.session import session_scope, vector_column_dimensions
from groundediq.errors import EmbeddingError
from groundediq.ids import document_id_for, source_id_for
from tests.conftest import register_local_source

pytestmark = pytest.mark.integration


def _counts(services: Any) -> tuple[int, int]:
    with session_scope(services.session_factory) as s:
        docs = s.scalar(select(func.count()).select_from(Document))
        chunks = s.scalar(select(func.count()).select_from(Chunk))
    return int(docs or 0), int(chunks or 0)


def _chunk_ids(services: Any, path: str) -> set[str]:
    with session_scope(services.session_factory) as s:
        rows = s.scalars(
            select(Chunk.id).join(Document).where(Document.relative_path == path)
        ).all()
    return {str(r) for r in rows}


# --- migrations -------------------------------------------------------------------------
def test_migration_creates_schema_with_vector_and_fts_indexes(
    services_factory: Callable[..., Any],
) -> None:
    services = services_factory()
    insp = inspect(services.engine)
    assert {"sources", "documents", "chunks", "alembic_version"} <= set(insp.get_table_names())
    with session_scope(services.session_factory) as s:
        assert vector_column_dimensions(s) == 384
        indexes = {
            r[0]
            for r in s.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'"))
        }
        assert {"ix_chunks_embedding_hnsw", "ix_chunks_search_tsv"} <= indexes
        method = s.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw'")
        ).scalar_one()
        assert "hnsw" in method and "vector_cosine_ops" in method


def test_migration_downgrade_and_upgrade_roundtrip(db_url: str) -> None:
    from alembic import command
    from alembic.config import Config

    from tests.conftest import REPO_ROOT

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")


# --- indexing ---------------------------------------------------------------------------
def test_index_persists_documents_chunks_embeddings_and_metadata(indexed: Any) -> None:
    docs, chunks = _counts(indexed)
    assert docs == 8 and chunks > docs
    with session_scope(indexed.session_factory) as s:
        doc = s.get(Document, document_id_for(source_id_for("seed-docs"), "configuration.md"))
        assert doc is not None
        assert doc.title == "Tessera Configuration"
        assert doc.relative_path == "configuration.md"  # relative, not absolute
        assert any(h["text"] == "Worker settings" for h in doc.headings)
        chunk = s.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.chunk_index)
        ).first()
        assert chunk is not None
        assert chunk.embedding_model == "hash-v1:384"
        assert len(chunk.embedding) == 384
        assert chunk.start_line >= 1 and chunk.end_line >= chunk.start_line
        nested = s.get(
            Document, document_id_for(source_id_for("seed-docs"), "notes/contributed-runbook.md")
        )
        assert nested is not None
        source = s.get(Source, indexed.test_source_id)
        assert source is not None and source.last_index_status == "success"
        assert source.last_indexed_at is not None


def test_chunk_line_ranges_match_source_file(indexed: Any) -> None:
    corpus: Path = indexed.test_corpus
    with session_scope(indexed.session_factory) as s:
        for chunk, path in s.execute(select(Chunk, Document.relative_path).join(Document)):
            lines = (corpus / path).read_text().splitlines()
            assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_reindex_unchanged_is_noop(indexed: Any) -> None:
    before = _chunk_ids(indexed, "api.md")
    report = indexed.indexer.index_source(indexed.test_source_id)
    assert (report.unchanged, report.added, report.changed, report.deleted) == (8, 0, 0, 0)
    assert _chunk_ids(indexed, "api.md") == before


def test_changed_document_is_replaced_atomically(indexed: Any) -> None:
    corpus: Path = indexed.test_corpus
    old_ids = _chunk_ids(indexed, "api.md")
    (corpus / "api.md").write_text("# Tessera HTTP API\n\nThe API moved to /v3 entirely.\n")
    report = indexed.indexer.index_source(indexed.test_source_id)
    assert report.changed == 1 and report.unchanged == 7
    new_ids = _chunk_ids(indexed, "api.md")
    assert new_ids and not (new_ids & old_ids)
    with session_scope(indexed.session_factory) as s:
        texts = s.scalars(
            select(Chunk.text).join(Document).where(Document.relative_path == "api.md")
        ).all()
    assert texts == ["# Tessera HTTP API\n\nThe API moved to /v3 entirely."]


def test_added_and_deleted_files(indexed: Any) -> None:
    corpus: Path = indexed.test_corpus
    (corpus / "new.md").write_text("# New\n\nBrand new page.\n")
    (corpus / "security.md").unlink()
    report = indexed.indexer.index_source(indexed.test_source_id)
    assert (report.added, report.deleted) == (1, 1)
    assert _chunk_ids(indexed, "security.md") == set()  # cascade removed its chunks
    assert _chunk_ids(indexed, "new.md")


def test_genuinely_empty_source_removes_stale_documents(indexed: Any) -> None:
    corpus: Path = indexed.test_corpus
    shutil.rmtree(corpus)
    corpus.mkdir()
    report = indexed.indexer.index_source(indexed.test_source_id)
    assert report.status == "success" and report.deleted == 8
    assert _counts(indexed) == (0, 0)


def test_failed_scan_preserves_existing_index(indexed: Any) -> None:
    before = _counts(indexed)
    shutil.rmtree(indexed.test_corpus)  # root disappears: scan failure, not "empty"
    report = indexed.indexer.index_source(indexed.test_source_id)
    assert report.status == "failed" and report.deleted == 0
    assert _counts(indexed) == before
    with session_scope(indexed.session_factory) as s:
        source = s.get(Source, indexed.test_source_id)
        assert source is not None and source.last_index_status == "failed"


def test_unreadable_file_keeps_previous_version(indexed: Any) -> None:
    corpus: Path = indexed.test_corpus
    old = _chunk_ids(indexed, "api.md")
    (corpus / "api.md").write_bytes(b"\xff\xfe invalid utf8")
    report = indexed.indexer.index_source(indexed.test_source_id)
    assert report.status == "partial" and report.failed == 1 and report.deleted == 0
    assert _chunk_ids(indexed, "api.md") == old


def test_embedding_failure_keeps_previous_version(indexed: Any) -> None:
    corpus: Path = indexed.test_corpus
    old = _chunk_ids(indexed, "api.md")
    (corpus / "api.md").write_text("# changed\n\nnew text\n")

    class Broken:
        model_id = indexed.embedder.model_id
        dimensions = 384

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("model crashed")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingError("model crashed")

    from groundediq.ingestion.indexer import Indexer

    report = Indexer(indexed.session_factory, Broken(), indexed.settings).index_source(
        indexed.test_source_id
    )  # type: ignore[arg-type]
    assert report.status == "partial" and report.failed == 1
    assert _chunk_ids(indexed, "api.md") == old


def test_chunking_config_change_triggers_reindex(
    indexed: Any, services_factory: Callable[..., Any]
) -> None:
    other = services_factory(
        allowed_source_roots=[str(indexed.test_corpus.parent)], chunk_size=300, chunk_overlap=50
    )
    report = other.indexer.index_source(indexed.test_source_id)
    assert report.changed == 8 and report.unchanged == 0


def test_concurrent_indexing_is_rejected(indexed: Any) -> None:
    from groundediq.errors import IndexingInProgressError
    from groundediq.ingestion.indexer import _lock_key

    with indexed.engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": _lock_key(indexed.test_source_id)})
        with pytest.raises(IndexingInProgressError):
            indexed.indexer.index_source(indexed.test_source_id)
        conn.execute(
            text("SELECT pg_advisory_unlock(:k)"), {"k": _lock_key(indexed.test_source_id)}
        )


def test_git_source_end_to_end(services_factory: Callable[..., Any], tmp_path: Path) -> None:
    repo = tmp_path / "origin"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, env=env)  # noqa: E731
    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@e.com")
    run("config", "user.name", "t")
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("# Guide\n\nGit-sourced content about widgets.\n")
    run("add", "-A")
    run("commit", "-q", "-m", "c1")
    url = f"file://{repo}"
    services = services_factory(allowed_git_repositories=[url], git_allow_file_urls=True)

    from groundediq.ingestion.sources import SourceConfig, sync_sources

    cfg = SourceConfig(name="git-docs", type="git", location=url, ref="main", subdirectory="docs")
    with session_scope(services.session_factory) as s:
        sync_sources(s, [cfg])
    report = services.indexer.index_source(cfg.id)
    assert report.status == "success" and report.added == 1
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, env=env
    ).stdout.strip()
    assert report.revision == head
    with session_scope(services.session_factory) as s:
        src = s.get(Source, cfg.id)
        assert src is not None and src.last_indexed_revision == head
        doc = s.scalars(select(Document).where(Document.source_id == cfg.id)).one()
        assert doc.relative_path == "guide.md" and doc.source_revision == head


def test_sources_removed_from_config_are_disabled_not_deleted(indexed: Any) -> None:
    from groundediq.ingestion.sources import sync_sources

    with session_scope(indexed.session_factory) as s:
        sync_sources(s, [])
    with session_scope(indexed.session_factory) as s:
        source = s.get(Source, indexed.test_source_id)
        assert source is not None and source.enabled is False
    assert _counts(indexed)[0] == 8
    # Disabled sources are excluded from retrieval.
    assert indexed.retrieval.search("coordinator port").results == []


def test_register_helper_requires_allowed_root(
    services_factory: Callable[..., Any], tmp_path: Path
) -> None:
    services = services_factory()  # allowed roots = seed_docs only
    sid = register_local_source(services, "outside", tmp_path)
    report = services.indexer.index_source(sid)
    assert report.status == "failed" and "ALLOWED_SOURCE_ROOTS" in report.errors["<source>"]
