"""Fixtures for GitHub-ingestion integration tests (offline: local TLS git server)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from groundediq.embeddings.hashing import HashingEmbeddingProvider
from groundediq.ingestion.github_fetch import FetchGuard
from groundediq.llm.mock import MockLLMProvider
from groundediq.services import AppServices, build_services
from tests.conftest import make_settings
from tests.support.git_server import GitServer, git_server, openssl_available

PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


class CountingEmbedder(HashingEmbeddingProvider):
    """Hashing embedder that counts how many texts were embedded (re-embedding checks)."""

    def __init__(self, dims: int = 384) -> None:
        super().__init__(dims)
        self.embedded = 0

    def embed_documents(self, texts: Any) -> list[list[float]]:
        self.embedded += len(texts)
        return super().embed_documents(texts)


@dataclass
class GitHubEnv:
    server: GitServer
    services: AppServices
    embedder: CountingEmbedder
    data_dir: Path
    make: Callable[..., AppServices]

    def run_worker(self, services: AppServices | None = None) -> bool:
        svc = services or self.services
        worker = svc.new_worker()
        return worker.run_once()


@pytest.fixture
def github_env(db_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GitHubEnv]:
    if not openssl_available():
        pytest.skip("openssl CLI not available for the local TLS git server")
    for var in PROXY_VARS:  # the guard refuses proxies by default (tested separately)
        monkeypatch.delenv(var, raising=False)
    created: list[AppServices] = []
    with git_server(tmp_path / "git") as server:
        data_dir = tmp_path / "data"

        def make(
            *,
            allowlist: list[str] | None = None,
            public: bool = False,
            resolver_ips: list[str] | None = None,
            embedder: CountingEmbedder | None = None,
            **overrides: Any,
        ) -> AppServices:
            settings = make_settings(
                database_url=db_url,
                allowed_github_repositories=allowlist
                if allowlist is not None
                else ["https://github.com/acme/docs"],
                allow_public_github_sources=public,
                gkb_data_dir=str(data_dir),
                **overrides,
            )
            ips = resolver_ips or ["127.0.0.1"]
            guard = FetchGuard(
                settings,
                resolver=lambda _h, _p: ips,
                # Test seam: allow loopback for the local server unless a test overrides it.
                ip_allowed=lambda ip: ip == "127.0.0.1",
                port=server.port,
                extra_env={"GIT_SSL_CAINFO": str(server.ca_file)},
            )
            svc = build_services(
                settings,
                embedder=embedder or CountingEmbedder(),
                llm=MockLLMProvider(),
                fetch_guard=guard,
            )
            created.append(svc)
            return svc

        embedder = CountingEmbedder()
        services = make(embedder=embedder)
        yield GitHubEnv(
            server=server, services=services, embedder=embedder, data_dir=data_dir, make=make
        )
        for svc in created:
            svc.close()
