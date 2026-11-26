"""Opt-in live integration tests. Never run by default and never in CI.

Enable individually (each makes real network requests):

    GKB_LIVE_GITHUB=1  uv run pytest -m live_github   # anonymous requests to github.com
                                                    # (octocat/Hello-World only, no credentials)
    GKB_LIVE_OLLAMA=1  uv run pytest -m live_ollama   # local Ollama at OLLAMA_BASE_URL
    GKB_LIVE_GROK=1    uv run pytest -m live_grok     # sends a tiny synthetic prompt to xAI;
                                                    # requires XAI_API_KEY in the environment

They need TEST_DATABASE_URL only where noted. No real secret is ever stored in the repo.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from groundediq.llm.base import ChatMessage
from tests.conftest import make_settings

SAMPLE_REPO = "https://github.com/octocat/Hello-World"
# Captured at import: the autouse env-isolation fixture clears Settings variables per test.
_XAI_KEY = os.environ.get("XAI_API_KEY", "")


@pytest.mark.live_github
@pytest.mark.skipif(os.environ.get("GKB_LIVE_GITHUB") != "1", reason="set GKB_LIVE_GITHUB=1")
def test_live_github_pinned_resolve_and_fetch_by_sha(tmp_path: Path) -> None:
    from groundediq.ingestion.github import parse_github_url
    from groundediq.ingestion.github_fetch import FetchGuard, GitRunner, RepoCache
    from groundediq.storage import StorageLayout

    settings = make_settings(gkb_data_dir=str(tmp_path), allow_public_github_sources=True)
    guard = FetchGuard(settings)  # production resolver + public-IP policy
    repo = parse_github_url(SAMPLE_REPO)
    runner = GitRunner(guard, 60)
    out = runner.network(
        ["ls-remote", "--symref", "--", repo.fetch_url, "HEAD"], cwd=None, token=None
    )
    sha = next(
        line.split("\t")[0]
        for line in out.splitlines()
        if line.endswith("\tHEAD") and not line.startswith("ref:")
    )
    cache = RepoCache(StorageLayout(settings), runner, settings)
    path = cache.ensure(repo.identity)
    assert cache.fetch(path, repo, sha, None) is True
    assert cache.fetch(path, repo, sha, None) is False  # cached: no network
    assert "[remote" not in (path / "config").read_text()


@pytest.mark.live_ollama
@pytest.mark.skipif(os.environ.get("GKB_LIVE_OLLAMA") != "1", reason="set GKB_LIVE_OLLAMA=1")
def test_live_ollama_health_and_json() -> None:
    from groundediq.llm.factory import build_named_provider

    provider = build_named_provider("ollama", make_settings(llm_provider="ollama"))
    assert provider.health().ok, provider.health().detail
    out = provider.generate_json(
        [ChatMessage("user", 'Return {"ok": true} as JSON.')],
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    )
    assert "ok" in out


@pytest.mark.live_grok
@pytest.mark.skipif(
    os.environ.get("GKB_LIVE_GROK") != "1" or not _XAI_KEY,
    reason="set GKB_LIVE_GROK=1 and XAI_API_KEY",
)
def test_live_grok_responses_api() -> None:
    from groundediq.llm.factory import build_named_provider

    provider = build_named_provider(
        "grok", make_settings(llm_provider="ollama", xai_api_key=_XAI_KEY)
    )
    out = provider.generate_json([ChatMessage("user", 'Reply with exactly {"ok": true}')], {})
    assert "ok" in out
