"""Jobs (cancel, crash recovery, shutdown), purge, storage sweep and the HTTP contract."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update

from groundediq.api.app import create_app
from groundediq.db.models import IndexJob, IndexRevision, Source, StorageCleanup
from groundediq.db.session import session_scope
from groundediq.errors import EmbeddingError, SourceBusyError
from tests.integration.conftest import CountingEmbedder, GitHubEnv
from tests.support.fake_llm import FakeProvider

pytestmark = pytest.mark.integration

URL = "https://github.com/acme/docs"
FILES = {"docs/guide.md": "# Guide\n\nWidgets use WIDGET_MODE=fast.\n"}
HDR = {"X-GroundedIQ-Client": "test"}


def _register(
    env: GitHubEnv, ref: str = "main", sub: str | None = "docs"
) -> tuple[uuid.UUID, uuid.UUID]:
    r = env.services.registration.register(URL, ref, sub)  # type: ignore[union-attr]
    return uuid.UUID(r.source_id), uuid.UUID(r.job_id)


# --- jobs ---------------------------------------------------------------------------------
def test_cancel_queued_and_finished_jobs(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    _source_id, job_id = _register(github_env)
    jobs = github_env.services.jobs
    assert jobs is not None
    assert jobs.request_cancel(job_id) == "cancelled"
    from groundediq.errors import JobNotCancellableError

    with pytest.raises(JobNotCancellableError):
        jobs.request_cancel(job_id)
    assert github_env.run_worker() is False  # nothing left to claim


def test_cancel_running_job_discards_staging_and_keeps_published(github_env: GitHubEnv) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    published = github_env.services.catalog.get_source(source_id).published_revision
    repo.commit({"docs/guide.md": "# Guide\n\nchanged\n", "docs/b.md": "# B\n\nbbb\n"})
    job_id, _ = github_env.services.registration.refresh(source_id)  # type: ignore[union-attr]
    # Simulate a cancel request arriving while the job runs.
    with session_scope(github_env.services.session_factory) as s:
        s.execute(
            update(IndexJob).where(IndexJob.id == uuid.UUID(job_id)).values(cancel_requested=True)
        )
    with session_scope(github_env.services.session_factory) as s:
        s.execute(
            update(IndexJob).where(IndexJob.id == uuid.UUID(job_id)).values(cancel_requested=False)
        )
    worker = github_env.services.new_worker()
    claimed = github_env.services.jobs.claim(worker.worker_id)  # type: ignore[union-attr]
    assert claimed is not None
    with session_scope(github_env.services.session_factory) as s:
        s.execute(update(IndexJob).where(IndexJob.id == claimed.id).values(cancel_requested=True))
    worker._execute(claimed)
    job = github_env.services.catalog.get_job(claimed.id)
    assert job.status == "cancelled"
    info = github_env.services.catalog.get_source(source_id)
    assert info.published_revision.id == published.id  # type: ignore[union-attr]
    with session_scope(github_env.services.session_factory) as s:
        assert (
            s.scalar(
                select(text("count(*)"))
                .select_from(IndexRevision)
                .where(IndexRevision.status == "staging")
            )
            == 0
        )


def test_crashed_worker_job_is_recovered_and_staging_dropped(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    source_id, job_id = _register(github_env)
    with session_scope(github_env.services.session_factory) as s:
        s.execute(
            update(IndexJob).where(IndexJob.id == job_id).values(
                status="running", attempt=1, worker_id="dead",
                lease_expires_at=datetime.now(UTC) - timedelta(minutes=5),
            )
        )  # fmt: skip
        s.add(
            IndexRevision(
                id=uuid.uuid4(),
                source_id=source_id,
                status="staging",
                config_hash="x",
                job_id=job_id,
                stats={},
            )
        )
    report = github_env.services.jobs.recover_stale()  # type: ignore[union-attr]
    assert report["requeued"] == 1 and report["staging_dropped"] == 1
    job = github_env.services.catalog.get_job(job_id)
    assert job.status == "queued" and job.error_code == "worker_lost"
    # Exhausted attempts -> failed.
    with session_scope(github_env.services.session_factory) as s:
        s.execute(
            update(IndexJob).where(IndexJob.id == job_id).values(
                status="running", attempt=3, max_attempts=3, worker_id="dead",
                lease_expires_at=datetime.now(UTC) - timedelta(minutes=5),
            )
        )  # fmt: skip
    assert github_env.services.jobs.recover_stale()["failed"] == 1  # type: ignore[union-attr]


def test_graceful_shutdown_requeues_without_consuming_attempt(github_env: GitHubEnv) -> None:
    github_env.server.create_repo(
        "acme", "docs", {f"docs/{i}.md": f"# {i}\n\nbody {i}\n" for i in range(3)}
    )
    source_id, job_id = _register(github_env)
    worker = github_env.services.new_worker()
    claimed = github_env.services.jobs.claim(worker.worker_id)  # type: ignore[union-attr]
    assert claimed is not None and claimed.attempt == 1
    worker.request_stop()
    worker._execute(claimed)
    job = github_env.services.catalog.get_job(job_id)
    assert job.status == "queued" and job.attempt == 0
    assert github_env.services.catalog.get_source(source_id).query_state == "indexing"


# --- purge & sweep ----------------------------------------------------------------------------
def test_purge_keeps_shared_cache_until_last_source(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", {**FILES, "other/x.md": "# X\n\nx\n"})
    a, _ = _register(github_env, sub="docs")
    b, _ = _register(github_env, sub="other")
    github_env.run_worker()
    github_env.run_worker()
    caches = list((github_env.data_dir / "git-mirrors").glob("*.git"))
    assert len(caches) == 1
    maint = github_env.services.maintenance
    assert maint is not None
    assert maint.purge_source(a)["storage_cleanup"] == "shared_cache_retained"
    assert caches[0].exists()
    out = maint.purge_source(b)
    assert out["storage_cleanup"] == "done" and not caches[0].exists()
    with session_scope(github_env.services.session_factory) as s:
        assert s.scalar(select(text("count(*)")).select_from(Source)) == 0
        assert (
            s.scalar(
                select(text("count(*)"))
                .select_from(StorageCleanup)
                .where(StorageCleanup.status == "pending")
            )
            == 0
        )


def test_purge_refuses_running_job_and_config_sources(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    source_id, job_id = _register(github_env)
    with session_scope(github_env.services.session_factory) as s:
        s.execute(
            update(IndexJob).where(IndexJob.id == job_id).values(status="running", worker_id="w")
        )
    with pytest.raises(SourceBusyError):
        github_env.services.maintenance.purge_source(source_id)  # type: ignore[union-attr]
    from groundediq.errors import ForbiddenOperationError
    from groundediq.ingestion.sources import SourceConfig, sync_sources
    from tests.conftest import SEED_DOCS

    cfg = SourceConfig(name="seed", type="local", location=str(SEED_DOCS))
    with session_scope(github_env.services.session_factory) as s:
        sync_sources(s, [cfg])
    with pytest.raises(ForbiddenOperationError):
        github_env.services.maintenance.purge_source(cfg.id)  # type: ignore[union-attr]


def test_purge_cancels_queued_jobs(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.services.maintenance.purge_source(source_id)  # type: ignore[union-attr]
    assert github_env.run_worker() is False


def test_sweep_dry_run_changes_nothing_and_ttl_eviction(github_env: GitHubEnv) -> None:
    import os
    import time

    github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    github_env.run_worker()
    stray = github_env.data_dir / "git-mirrors" / ("f" * 32 + ".git")
    stray.mkdir()
    (stray / "x").write_text("x")
    old = time.time() - 40 * 86400
    os.utime(stray, (old, old))
    maint = github_env.services.maintenance
    assert maint is not None
    dry = maint.sweep(apply=False)
    assert stray.exists() and any("unreferenced past TTL" in n for n in dry.notes)
    applied = maint.sweep(apply=True)
    assert not stray.exists() and applied.git_caches_deleted >= 1
    # The referenced cache survives.
    assert len(list((github_env.data_dir / "git-mirrors").glob("*.git"))) == 1
    assert github_env.services.catalog.get_source(source_id).query_state == "ready"


# --- HTTP API -----------------------------------------------------------------------------------
@pytest.fixture
def api(github_env: GitHubEnv) -> Iterator[TestClient]:
    with TestClient(create_app(github_env.services)) as client:
        yield client


def test_github_endpoints_contract(api: TestClient, github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    body = {"repository_url": URL, "ref": "main", "subdirectory": "docs"}
    assert (
        api.post("/api/sources/github", json=body).json()["error"]["code"]
        == "client_header_required"
    )
    r = api.post("/api/sources/github", json=body, headers=HDR)
    assert r.status_code == 202, r.text
    data = r.json()
    assert data["job_status"] == "queued" and data["access_policy"] == "allowlist"
    assert r.headers["location"] == f"/api/sources/{data['source_id']}"
    again = api.post("/api/sources/github", json=body, headers=HDR)
    assert again.status_code == 200 and again.json()["job_id"] == data["job_id"]

    src = api.get(f"/api/sources/{data['source_id']}").json()
    assert src["query_state"] == "indexing" and src["latest_job"]["status"] == "queued"
    q = api.post("/api/search", json={"query": "widget", "source_id": data["source_id"]})
    assert q.status_code == 409 and q.json()["error"]["details"]["state"] == "indexing"

    github_env.run_worker()
    src = api.get(f"/api/sources/{data['source_id']}").json()
    assert (
        src["query_state"] == "ready"
        and src["published_revision"]["commit_sha"] == data["resolved_commit_sha"]
    )
    job = api.get(f"/api/jobs/{data['job_id']}").json()
    assert job["status"] == "succeeded" and job["progress"]["added"] == 1
    assert api.get(f"/api/sources/{data['source_id']}/jobs").json()[0]["id"] == data["job_id"]
    scoped = api.post(
        "/api/search", json={"query": "widget mode", "source_id": data["source_id"]}
    ).json()
    assert scoped["index_commit_sha"] == data["resolved_commit_sha"]
    assert {r["source_id"] for r in scoped["results"]} == {data["source_id"]}

    refresh = api.post(f"/api/sources/{data['source_id']}/refresh", headers=HDR)
    assert refresh.status_code == 202
    cancel = api.post(f"/api/jobs/{refresh.json()['job_id']}/cancel", headers=HDR)
    assert cancel.json()["status"] == "cancelled"
    assert api.post(f"/api/jobs/{refresh.json()['job_id']}/cancel", headers=HDR).status_code == 409

    deleted = api.delete(f"/api/sources/{data['source_id']}", headers=HDR)
    assert deleted.status_code == 200 and deleted.json()["purged"] is True
    assert api.get(f"/api/sources/{data['source_id']}").status_code == 404
    assert (
        api.post("/api/search", json={"query": "x", "source_id": data["source_id"]}).json()[
            "error"
        ]["code"]
        == "source_not_found"
    )


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"repository_url": "git@github.com:acme/docs.git"}, 422, "invalid_repository_url"),
        ({"repository_url": "https://gitlab.com/acme/docs"}, 422, "invalid_repository_url"),
        ({"repository_url": URL, "ref": "../x"}, 422, "invalid_ref"),
        ({"repository_url": URL, "subdirectory": "../etc"}, 422, "unsafe_subdirectory"),
        ({"repository_url": "https://github.com/other/repo"}, 403, "github_repository_not_allowed"),
        ({"repository_url": URL, "extra": 1}, 422, "validation_error"),
    ],
)
def test_github_endpoint_rejections(
    api: TestClient, body: dict[str, Any], status: int, code: str
) -> None:
    r = api.post("/api/sources/github", json=body, headers=HDR)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code


def test_github_disabled_when_no_policy(github_env: GitHubEnv) -> None:
    svc = github_env.make(allowlist=[], public=False)
    with TestClient(create_app(svc)) as client:
        r = client.post("/api/sources/github", json={"repository_url": URL}, headers=HDR)
        assert r.status_code == 403 and r.json()["error"]["code"] == "github_sources_disabled"
        info = client.get("/api/info").json()
        assert info["github"]["enabled"] is False


def test_host_header_validation(api: TestClient) -> None:
    assert api.get("/health", headers={"host": "evil.example"}).status_code == 400
    assert api.get("/health", headers={"host": "127.0.0.1:8000"}).status_code == 200
    assert api.get("/health", headers={"host": "localhost:8000"}).status_code == 200


def test_cors_preflight_allows_client_header_only_for_allowed_origins(api: TestClient) -> None:
    pre = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-groundediq-client",
    }
    ok = api.options("/api/sources/github", headers=pre)
    assert (
        ok.status_code == 200
        and "x-groundediq-client" in ok.headers["access-control-allow-headers"].lower()
    )
    bad = api.options("/api/sources/github", headers={**pre, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


# --- provider selection over HTTP ---------------------------------------------------------------
@pytest.fixture
def provider_api(indexed: Any) -> Iterator[tuple[TestClient, dict[str, FakeProvider]]]:
    from groundediq.llm.registry import ProviderRegistry

    fakes = {"ollama": FakeProvider("ollama"), "grok": FakeProvider("grok", remote=True)}
    indexed.providers = ProviderRegistry(indexed.settings, default=fakes["ollama"], overrides=fakes)
    indexed.answers._llm = fakes["ollama"]
    with TestClient(create_app(indexed)) as client:
        yield client, fakes


Q = {"question": "What port does the coordinator listen on for gRPC traffic?"}


def test_ask_default_explicit_and_metadata(
    provider_api: tuple[TestClient, dict[str, FakeProvider]],
) -> None:
    client, fakes = provider_api
    default = client.post("/api/ask", json=Q).json()
    assert (default["provider"], default["requested_provider"], default["llm_called"]) == (
        "ollama",
        None,
        True,
    )
    explicit = client.post("/api/ask", json={**Q, "llm_provider": "grok"}).json()
    assert (explicit["provider"], explicit["model"], explicit["requested_provider"]) == (
        "grok",
        "grok-model",
        "grok",
    )
    assert fakes["grok"].calls == 1 and fakes["ollama"].calls == 1
    ollama = client.post("/api/ask", json={**Q, "llm_provider": "ollama"}).json()
    assert ollama["provider"] == "ollama"


def test_ask_invalid_and_unconfigured_providers(indexed: Any) -> None:
    with TestClient(create_app(indexed)) as client:
        bad = client.post("/api/ask", json={**Q, "llm_provider": "gpt"})
        assert bad.status_code == 422
        mock = client.post("/api/ask", json={**Q, "llm_provider": "mock"})
        assert mock.status_code == 422  # mock is not selectable per request
        grok = client.post("/api/ask", json={**Q, "llm_provider": "grok"})
        assert grok.status_code == 503
        err = grok.json()["error"]
        assert err["code"] == "llm_provider_not_configured" and err["details"] == {
            "provider": "grok"
        }
        providers = {p["name"]: p for p in client.get("/api/info").json()["llm_providers"]}
        assert providers["grok"]["configured"] is False and providers["grok"]["is_remote"] is True


def test_provider_failures_are_typed_and_never_fall_back(
    provider_api: tuple[TestClient, dict[str, FakeProvider]],
) -> None:
    client, fakes = provider_api
    fakes["grok"].fail = "unavailable"
    r = client.post("/api/ask", json={**Q, "llm_provider": "grok"})
    assert r.status_code == 503 and r.json()["error"]["details"] == {"provider": "grok"}
    fakes["grok"].fail = "timeout"
    r = client.post("/api/ask", json={**Q, "llm_provider": "grok"})
    assert r.status_code == 504 and r.json()["error"]["code"] == "llm_provider_timeout"
    fakes["ollama"].fail = "unavailable"
    r = client.post("/api/ask", json=Q)
    assert r.status_code == 503 and r.json()["error"]["details"] == {"provider": "ollama"}
    assert fakes["grok"].successes == 0 and fakes["ollama"].successes == 0


def test_concurrent_http_requests_with_different_providers(
    provider_api: tuple[TestClient, dict[str, FakeProvider]],
) -> None:
    client, _fakes = provider_api

    def ask(i: int) -> str:
        name = "grok" if i % 2 else "ollama"
        out = client.post("/api/ask", json={**Q, "llm_provider": name}).json()
        assert out["answer"] == f"answered by {name}"
        return str(out["provider"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        names = list(pool.map(ask, range(24)))
    assert names.count("grok") == 12 and names.count("ollama") == 12


def test_abstention_before_generation_does_not_call_grok(
    provider_api: tuple[TestClient, dict[str, FakeProvider]],
) -> None:
    client, fakes = provider_api
    client.app.state.services.settings.retrieval_min_score = 0.99  # type: ignore[attr-defined]
    out = client.post("/api/ask", json={**Q, "llm_provider": "grok"}).json()
    assert out["insufficient_evidence"] and out["llm_called"] is False and fakes["grok"].calls == 0


def test_scoped_ask_never_cites_another_source(indexed: Any, tmp_path: Any) -> None:
    import shutil

    from groundediq.ingestion.sources import SourceConfig, sync_sources

    twin = tmp_path / "twin"
    shutil.copytree(indexed.test_corpus, twin)
    indexed.settings.allowed_source_roots.append(str(tmp_path))
    configs = [
        SourceConfig(name="seed-docs", type="local", location=str(indexed.test_corpus)),
        SourceConfig(name="twin", type="local", location=str(twin)),
    ]
    with session_scope(indexed.session_factory) as s:
        sync_sources(s, configs)  # one sync = both sources enabled
    twin_id = configs[1].id
    indexed.indexer.index_source(twin_id)
    with TestClient(create_app(indexed)) as client:
        for sid in (indexed.test_source_id, twin_id):
            out = client.post("/api/ask", json={**Q, "source_id": str(sid)}).json()
            assert out["insufficient_evidence"] is False
            assert {c["source_id"] for c in out["citations"]} == {str(sid)}
            assert {e["source_id"] for e in out["evidence"]} == {str(sid)}


class _FlakyEmbedder(CountingEmbedder):
    """Fails the first ``failures`` embedding calls with a transient embedding error."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    def embed_documents(self, texts: Any) -> list[list[float]]:
        if self.failures > 0:
            self.failures -= 1
            raise EmbeddingError("simulated embedding outage")
        return super().embed_documents(texts)


def test_transient_failure_is_retried_with_backoff_then_succeeds(github_env: GitHubEnv) -> None:
    github_env.server.create_repo("acme", "docs", FILES)
    svc = github_env.make(embedder=_FlakyEmbedder(failures=1))
    r = svc.registration.register(URL, "main", "docs")  # type: ignore[union-attr]
    source_id, job_id = uuid.UUID(r.source_id), uuid.UUID(r.job_id)

    assert github_env.run_worker(svc) is True
    job = svc.catalog.get_job(job_id)
    assert job.status == "queued" and job.phase == "retry_wait"
    assert job.attempt == 1 and job.error_category == "transient"
    assert job.error_code == "embedding_error"
    with session_scope(svc.session_factory) as s:
        not_before = s.scalar(select(IndexJob.not_before).where(IndexJob.id == job_id))
    assert not_before is not None and not_before > datetime.now(UTC)
    assert svc.catalog.get_source(source_id).published_revision is None
    # Backoff: not claimable before not_before.
    assert github_env.run_worker(svc) is False

    with session_scope(svc.session_factory) as s:
        s.execute(
            update(IndexJob)
            .where(IndexJob.id == job_id)
            .values(not_before=datetime.now(UTC) - timedelta(seconds=1))
        )
    assert github_env.run_worker(svc) is True
    job = svc.catalog.get_job(job_id)
    assert job.status == "succeeded" and job.attempt == 2
    assert svc.catalog.get_source(source_id).published_revision is not None


def test_transient_failure_fails_after_max_attempts_and_keeps_index(
    github_env: GitHubEnv,
) -> None:
    repo = github_env.server.create_repo("acme", "docs", FILES)
    source_id, _ = _register(github_env)
    assert github_env.run_worker() is True
    published = github_env.services.catalog.get_source(source_id).published_revision
    assert published is not None

    svc = github_env.make(embedder=_FlakyEmbedder(failures=100), index_job_max_attempts=1)
    repo.commit({"docs/guide.md": "# Guide\n\nWidgets use WIDGET_MODE=slow.\n"})
    job_id, _ = svc.registration.refresh(source_id)  # type: ignore[union-attr]
    assert github_env.run_worker(svc) is True
    job = svc.catalog.get_job(uuid.UUID(job_id))
    assert job.status == "failed" and job.error_category == "embedding"
    info = svc.catalog.get_source(source_id)
    assert info.published_revision is not None
    assert info.published_revision.id == published.id
    assert info.query_state == "ready"


def _last_lines(svc: Any, source_id: uuid.UUID) -> set[str]:
    hits = svc.retrieval.search("alpha beta", top_k=10, source_id=source_id).results
    return {h.text.strip().splitlines()[-1] for h in hits}


def test_partial_transient_failure_publishes_progress_and_retries_the_rest(
    github_env: GitHubEnv,
) -> None:
    repo = github_env.server.create_repo(
        "acme", "docs", {"docs/a.md": "# A\n\nalpha one\n", "docs/b.md": "# B\n\nbeta one\n"}
    )
    source_id, _ = _register(github_env)
    assert github_env.run_worker() is True
    first = github_env.services.catalog.get_source(source_id).published_revision
    assert first is not None

    svc = github_env.make(embedder=_FlakyEmbedder(failures=1))
    repo.commit({"docs/a.md": "# A\n\nalpha two\n", "docs/b.md": "# B\n\nbeta two\n"})
    job_id = uuid.UUID(svc.registration.refresh(source_id)[0])  # type: ignore[union-attr]
    assert github_env.run_worker(svc) is True

    job = svc.catalog.get_job(job_id)
    assert job.status == "queued" and job.phase == "retry_wait"
    assert job.error_code == "embedding_error"
    second = svc.catalog.get_source(source_id).published_revision
    assert second is not None and second.id != first.id  # the file that worked is live
    # Exactly one of the two changed files made it; the other still serves its old text.
    assert _last_lines(svc, source_id) in ({"alpha two", "beta one"}, {"alpha one", "beta two"})

    with session_scope(svc.session_factory) as s:
        s.execute(
            update(IndexJob)
            .where(IndexJob.id == job_id)
            .values(not_before=datetime.now(UTC) - timedelta(seconds=1))
        )
    assert github_env.run_worker(svc) is True
    job = svc.catalog.get_job(job_id)
    assert job.status == "succeeded" and job.attempt == 2
    assert _last_lines(svc, source_id) == {"alpha two", "beta two"}
