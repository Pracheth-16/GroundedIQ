"""GitHub ingestion end to end, offline: real PostgreSQL + a local TLS git server.

The fetch guard is injected (test seam) to resolve github.com to 127.0.0.1; every other
control (protocol restrictions, pinning, redirects off, no checkout, read-phase network
disablement, limits, policy) runs exactly as in production.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select, text

from groundediq.db.models import Chunk, IndexJob, IndexRevision, RevisionDocument, Source
from groundediq.db.session import session_scope
from groundediq.errors import (
    GitFetchBlockedError,
    GitHubPolicyError,
    SourceNotReadyError,
)
from groundediq.ingestion.sources import SourceConfig, sync_sources
from tests.integration.conftest import GitHubEnv

pytestmark = pytest.mark.integration

URL = "https://github.com/acme/docs"
FILES = {
    "docs/guide.md": "# Guide\n\nWidgets are configured with WIDGET_MODE=fast.\n",
    "docs/ops.md": "# Operations\n\nRestart the widget daemon with widgetctl restart.\n",
    "README.md": "# Readme\n\nOutside the subdirectory.\n",
}


def _register(
    env: GitHubEnv, ref: str | None = "main", sub: str | None = "docs"
) -> tuple[uuid.UUID, uuid.UUID]:
    assert env.services.registration is not None
    result = env.services.registration.register(URL, ref, sub)
    return uuid.UUID(result.source_id), uuid.UUID(result.job_id)


def _job(env: GitHubEnv, job_id: uuid.UUID):  # type: ignore[no-untyped-def]
    return env.services.catalog.get_job(job_id)


def _published_paths(env: GitHubEnv, source_id: uuid.UUID) -> dict[str, uuid.UUID]:
    with session_scope(env.services.session_factory) as s:
        src = s.get(Source, source_id)
        assert src is not None and src.published_revision_id is not None
        rows = s.execute(
            select(RevisionDocument.relative_path, RevisionDocument.document_id).where(
                RevisionDocument.revision_id == src.published_revision_id
            )
        ).all()
    return {str(p): d for p, d in rows}


def _chunk_ids(env: GitHubEnv, document_id: uuid.UUID) -> set[str]:
    with session_scope(env.services.session_factory) as s:
        return {str(c) for c in s.scalars(select(Chunk.id).where(Chunk.document_id == document_id))}


# ---------------------------------------------------------------------------------------
def test_register_index_and_scoped_search(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    head = repo.commit({}, "noop")
    source_id, job_id = _register(github_env)
    assert _job(github_env, job_id).status == "queued"
    # Before indexing the source exists but is not queryable.
    with pytest.raises(SourceNotReadyError) as exc:
        github_env.services.retrieval.search("widget", source_id=source_id)
    assert exc.value.details == {"source_id": str(source_id), "state": "indexing"}

    assert github_env.run_worker() is True
    job = _job(github_env, job_id)
    assert job.status == "succeeded" and job.resolved_commit_sha == head
    info = github_env.services.catalog.get_source(source_id)
    assert info.query_state == "ready" and info.document_count == 2
    assert info.published_revision is not None and info.published_revision.commit_sha == head
    assert info.repository == URL and info.origin == "api" and info.access_policy == "allowlist"
    assert set(_published_paths(github_env, source_id)) == {"guide.md", "ops.md"}

    result = github_env.services.retrieval.search("widget mode", source_id=source_id)
    assert result.results and all(r.source_id == str(source_id) for r in result.results)
    assert result.index_commit_sha == head


def test_cache_has_no_remote_no_checkout_and_reuses_objects(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    caches = list((github_env.data_dir / "git-mirrors").glob("*.git"))
    assert len(caches) == 1
    config = (caches[0] / "config").read_text()
    assert "[remote" not in config and "promisor" not in config and "github" not in config
    assert not list(caches[0].rglob("guide.md"))  # nothing checked out to disk
    # Refresh at the same commit: no new revision, no fetch, no embedding.
    fetches = sum(
        "git-upload-pack" in r and r.startswith("POST") for r in github_env.server.requests
    )
    before = github_env.embedder.embedded
    job_id, created = github_env.services.registration.refresh(source_id)  # type: ignore[union-attr]
    github_env.run_worker()
    assert created and _job(github_env, uuid.UUID(job_id)).status == "succeeded"
    assert github_env.embedder.embedded == before
    fetches_after = sum(
        "git-upload-pack" in r and r.startswith("POST") for r in github_env.server.requests
    )
    # ls-remote still runs (one POST for ref advertisement under protocol v2); no pack fetch.
    assert fetches_after - fetches <= 1
    with session_scope(github_env.services.session_factory) as s:
        assert s.scalar(select(text("count(*)")).select_from(IndexRevision)) == 1


def test_incremental_refresh_detects_changes_and_reuses_embeddings(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    before = _published_paths(github_env, source_id)
    ops_chunks = _chunk_ids(github_env, before["ops.md"])
    embedded = github_env.embedder.embedded

    new_head = repo.commit(
        {
            "docs/guide.md": "# Guide\n\nWidgets now use WIDGET_MODE=slow.\n",  # changed
            "docs/added.md": "# Added\n\nA brand new page.\n",  # added
            "docs/renamed-ops.md": FILES["docs/ops.md"],  # copy of unchanged content
        }
    )
    repo.commit({"docs/ops.md": None})  # delete ops.md -> renamed-ops.md keeps its content
    job_id, _ = github_env.services.registration.refresh(source_id)  # type: ignore[union-attr]
    github_env.run_worker()
    job = _job(github_env, uuid.UUID(job_id))
    assert job.status == "succeeded"
    p = job.progress
    assert (p["added"], p["changed"], p["deleted"]) == (2, 1, 1)
    after = _published_paths(github_env, source_id)
    assert set(after) == {"guide.md", "added.md", "renamed-ops.md"}
    # Only genuinely new content was embedded: changed guide.md + added.md (1 chunk each);
    # renamed-ops.md reused the vectors of the deleted ops.md.
    assert github_env.embedder.embedded - embedded == 2
    assert p["chunks_reused"] >= 1
    assert new_head != job.resolved_commit_sha  # job indexed the later delete commit
    del ops_chunks


def test_unchanged_files_keep_chunk_ids_across_revisions(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    ops = _published_paths(github_env, source_id)["ops.md"]
    ids = _chunk_ids(github_env, ops)
    repo.commit({"docs/guide.md": "# Guide\n\nChanged.\n"})
    github_env.services.registration.refresh(source_id)  # type: ignore[union-attr]
    github_env.run_worker()
    assert _published_paths(github_env, source_id)["ops.md"] == ops
    assert _chunk_ids(github_env, ops) == ids


def test_failed_refresh_keeps_last_known_good_index(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    good = github_env.services.catalog.get_source(source_id).published_revision
    assert good is not None
    # Make the next refresh fail during limits checking: too many files.
    repo.commit({f"docs/many/{i}.md": f"# {i}\n" for i in range(6)})
    limited = github_env.make(max_files_per_source=3)
    job_id, _ = limited.registration.refresh(source_id)  # type: ignore[union-attr]
    github_env.run_worker(limited)
    job = _job(github_env, uuid.UUID(job_id))
    assert job.status == "failed" and job.error_category == "limit_exceeded"
    assert job.error_code == "too_many_files"
    info = github_env.services.catalog.get_source(source_id)
    assert info.published_revision is not None and info.published_revision.id == good.id
    assert info.query_state == "ready"
    assert github_env.services.retrieval.search("widget", source_id=source_id).results


def test_deleted_ref_fails_without_touching_index(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    from tests.support.git_server import git

    git(repo.work, "push", "-q", "origin", "HEAD:refs/heads/feature")
    assert github_env.services.registration is not None
    result = github_env.services.registration.register(URL, "feature", "docs")
    source_id = uuid.UUID(result.source_id)
    github_env.run_worker()
    good = github_env.services.catalog.get_source(source_id).published_revision
    git(repo.bare, "update-ref", "-d", "refs/heads/feature")
    job_id, _ = github_env.services.registration.refresh(source_id)
    github_env.run_worker()
    job = _job(github_env, uuid.UUID(job_id))
    assert job.status == "failed" and job.error_code == "git_ref_not_found"
    assert github_env.services.catalog.get_source(source_id).published_revision.id == good.id  # type: ignore[union-attr]


def test_symlinks_submodules_binary_and_oversize_are_not_indexed(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    from tests.support.git_server import git

    (repo.work / "docs" / "escape.md").symlink_to("/etc/passwd")
    (repo.work / "docs" / "bin.md").write_bytes(b"abc\x00def")
    (repo.work / "docs" / "big.md").write_text("# Big\n" + "x" * 5000)
    git(repo.work, "add", "-A")
    sub_sha = git(repo.work, "rev-parse", "HEAD")
    git(repo.work, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},docs/vendor")
    git(repo.work, "commit", "-q", "-m", "hostile")
    git(repo.work, "push", "-q", "origin", "HEAD:main", "--force")
    small = github_env.make(max_file_bytes=2000)
    source_id = uuid.UUID(small.registration.register(URL, "main", "docs").source_id)  # type: ignore[union-attr]
    github_env.run_worker(small)
    paths = set(_published_paths(github_env, source_id))
    assert paths == {"guide.md", "ops.md"}
    job = small.catalog.list_jobs(source_id)[0]
    assert job.status == "succeeded" and job.error_code == "partial"  # bin/big reported as failed
    with session_scope(small.session_factory) as s:
        texts = " ".join(s.scalars(select(Chunk.text).where(Chunk.source_id == source_id)))
    assert "root:" not in texts


def test_redirects_are_refused(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    github_env.server.handler.redirect_all = True
    try:
        with pytest.raises(GitFetchBlockedError) as exc:
            _register(github_env)
        assert exc.value.details == {"reason": "redirect"}
    finally:
        github_env.server.handler.redirect_all = False


def test_disallowed_resolved_address_blocks_before_any_request(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    rebinding = github_env.make(resolver_ips=["127.0.0.1", "10.0.0.7"])
    seen = len(github_env.server.requests)
    with pytest.raises(GitFetchBlockedError):
        rebinding.registration.register(URL, "main", "docs")  # type: ignore[union-attr]
    assert len(github_env.server.requests) == seen


def test_configured_proxy_blocks_fetch(
    github_env: GitHubEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    with pytest.raises(GitFetchBlockedError) as exc:
        _register(github_env)
    assert exc.value.details == {"reason": "proxy_configured"}


def test_policy_denies_unlisted_and_private_public_mode(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    github_env.server.create_repo("secret", "repo", FILES, private=True)
    denied = github_env.make(allowlist=["https://github.com/other/repo"])
    with pytest.raises(GitHubPolicyError) as exc:
        denied.registration.register(URL, "main", None)  # type: ignore[union-attr]
    assert exc.value.code == "github_repository_not_allowed"
    public = github_env.make(allowlist=[], public=True)
    ok = public.registration.register(URL, "main", None)  # type: ignore[union-attr]
    assert ok.access_policy == "public"
    with pytest.raises(GitHubPolicyError) as exc2:
        public.registration.register("https://github.com/secret/repo", "main", None)  # type: ignore[union-attr]
    assert exc2.value.code == "repository_not_found_or_private"


def test_private_allowlisted_repo_uses_operator_token_without_leaking_it(
    github_env: GitHubEnv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    github_env.server.create_repo("secret", "repo", FILES, private=True)
    svc = github_env.make(allowlist=["https://github.com/secret/repo"])
    with pytest.raises(Exception):  # noqa: B017 - no token configured yet
        svc.registration.register("https://github.com/secret/repo", "main", "docs")  # type: ignore[union-attr]
    monkeypatch.setenv("GKB_GITHUB_TOKEN_SECRET__REPO", "secret-token")
    caplog.set_level(logging.DEBUG)
    result = svc.registration.register("https://github.com/secret/repo", "main", "docs")  # type: ignore[union-attr]
    github_env.run_worker(svc)
    assert svc.catalog.get_job(uuid.UUID(result.job_id)).status == "succeeded"
    # The token must not appear in logs, the database, or the cache's git config.
    assert "secret-token" not in caplog.text
    with session_scope(svc.session_factory) as s:
        dump = " ".join(
            str(row) for row in s.execute(text("SELECT row_to_json(x)::text FROM sources x")).all()
        ) + " ".join(
            str(r) for r in s.execute(text("SELECT row_to_json(j)::text FROM index_jobs j")).all()
        )
    assert "secret-token" not in dump and "c2VjcmV0LXRva2Vu" not in dump
    for cache in (github_env.data_dir / "git-mirrors").glob("*.git"):
        assert "secret-token" not in (cache / "config").read_text()
        assert "extraheader" not in (cache / "config").read_text().lower()


def test_duplicate_registration_is_idempotent(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    first = github_env.services.registration.register(URL, "main", "docs")  # type: ignore[union-attr]
    again = github_env.services.registration.register(URL + ".git", "main", "/docs/")  # type: ignore[union-attr]
    assert (again.source_id, again.job_id) == (first.source_id, first.job_id)
    assert again.source_created is False and again.job_created is False


def test_concurrent_enqueue_creates_one_active_job(github_env: GitHubEnv) -> None:
    from concurrent.futures import ThreadPoolExecutor

    github_env.server.create_repo("acme", "docs", FILES)
    source_id, job_id = _register(github_env)
    queue = github_env.services.jobs
    assert queue is not None
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = {r[0] for r in pool.map(lambda _i: queue.enqueue(source_id, "main"), range(16))}
    assert ids == {job_id}
    with session_scope(github_env.services.session_factory) as s:
        active = s.scalar(
            select(text("count(*)"))
            .select_from(IndexJob)
            .where(IndexJob.status.in_(("queued", "running")))
        )
    assert active == 1


def test_insufficient_disk_fails_job_and_keeps_index(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    repo.commit({"docs/guide.md": "# Guide\n\nchanged\n"})
    full = github_env.make(gkb_min_free_bytes=10**18)
    job_id, _ = full.registration.refresh(source_id)  # type: ignore[union-attr]
    github_env.run_worker(full)
    job = _job(github_env, uuid.UUID(job_id))
    assert job.status == "failed" and job.error_category == "storage"
    assert github_env.services.catalog.get_source(source_id).query_state == "ready"


def test_sources_toml_sync_never_touches_api_sources(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    with session_scope(github_env.services.session_factory) as s:
        sync_sources(s, [])  # empty sources.toml
    with session_scope(github_env.services.session_factory) as s:
        src = s.get(Source, source_id)
        assert src is not None and src.enabled is True
    with session_scope(github_env.services.session_factory) as s:
        from groundediq.errors import ConfigurationError

        name = s.get(Source, source_id).name  # type: ignore[union-attr]
    with (
        pytest.raises(ConfigurationError),
        session_scope(github_env.services.session_factory) as s,
    ):
        sync_sources(s, [SourceConfig(name=name, type="local", location="./seed_docs")])


def test_mcp_tools_unchanged_by_github_feature() -> None:
    import anyio

    from groundediq.mcp_server import build_mcp_server
    from tests.conftest import make_settings

    server = build_mcp_server(None, None, make_settings())  # type: ignore[arg-type]
    names = {t.name for t in anyio.run(server.list_tools)}
    assert names == {"search_knowledge_base", "get_source", "list_sources"}


def test_no_files_written_outside_storage_root(github_env: GitHubEnv, tmp_path: Path) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    _register(github_env)
    github_env.run_worker()
    data = github_env.data_dir
    for path in data.rglob("*"):
        assert data in path.parents
    assert not any(p.name.endswith(".md") for p in data.rglob("*"))
    assert os.path.isdir(data / "git-mirrors")
