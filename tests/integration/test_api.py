from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from groundediq.api.app import create_app
from groundediq.errors import ProviderUnavailableError
from groundediq.llm.base import ChatMessage, ProviderHealth

pytestmark = pytest.mark.integration


@pytest.fixture
def client(indexed: Any) -> Iterator[TestClient]:
    with TestClient(create_app(indexed)) as c:
        c.services = indexed  # type: ignore[attr-defined]
        yield c


def test_health_ready_info(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["checks"]["vector_dimensions"]["ok"] is True
    assert body["checks"]["index"]["reindex_required"] is False
    info = client.get("/api/info").json()
    assert info["llm_provider"] == "mock" and info["llm_is_remote"] is False
    assert "key" not in str(info).lower()


def test_search_endpoint(client: TestClient) -> None:
    r = client.post("/api/search", json={"query": "coordinator gRPC port", "top_k": 2})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    first = body["results"][0]
    assert {
        "chunk_id",
        "document_id",
        "source_id",
        "path",
        "start_line",
        "end_line",
        "similarity",
    } <= set(first)
    assert r.headers["x-request-id"]


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 999},
        {"query": "x", "extra": 1},
        {"query": "x", "mode": "bm25"},
        {"query": "x", "source_id": "../../etc"},
        {},
    ],
)
def test_search_validation_errors(client: TestClient, payload: dict[str, Any]) -> None:
    r = client.post("/api/search", json=payload)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error" and err["request_id"]


def test_service_level_validation_maps_to_422(client: TestClient) -> None:
    r = client.post("/api/search", json={"query": "x", "top_k": 30})  # > RETRIEVAL_MAX_TOP_K
    assert r.status_code == 422 and "top_k" in r.json()["error"]["message"]
    r = client.post("/api/search", json={"query": "x", "mode": "hybrid"})
    assert r.status_code == 422 and "Hybrid" in r.json()["error"]["message"]


def test_ask_endpoint_returns_structured_citations(client: TestClient) -> None:
    r = client.post(
        "/api/ask", json={"question": "What port does the coordinator listen on for gRPC traffic?"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["insufficient_evidence"] is False
    cite = body["citations"][0]
    assert cite["chunk_id"] in {e["chunk_id"] for e in body["evidence"]}
    assert cite["quote_verified"] is True


def test_ask_abstains_on_unrelated_question(client: TestClient) -> None:
    client.services.settings.retrieval_min_score = 0.22  # type: ignore[attr-defined]
    r = client.post("/api/ask", json={"question": "Best sourdough bread recipe?"})
    body = r.json()
    assert body["insufficient_evidence"] is True and body["citations"] == []
    assert body["answer"].startswith("I could not find sufficient evidence")


def test_sources_and_documents(client: TestClient) -> None:
    sources = client.get("/api/sources").json()
    assert len(sources) == 1 and sources[0]["document_count"] == 8
    sid = sources[0]["id"]
    docs = client.get(f"/api/sources/{sid}/documents").json()
    api_doc = next(d for d in docs if d["path"] == "api.md")
    detail = client.get(f"/api/sources/{sid}/documents/{api_doc['id']}").json()
    assert detail["document"]["title"] == "Tessera HTTP API"
    assert detail["chunks"][0]["start_line"] >= 1


def test_not_found_and_path_parameters_are_uuids(client: TestClient) -> None:
    sid = client.get("/api/sources").json()[0]["id"]
    zero = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/sources/{zero}").status_code == 404
    assert client.get(f"/api/sources/{sid}/documents/{zero}").status_code == 404
    # A real document requested under the wrong source is also 404.
    docs = client.get(f"/api/sources/{sid}/documents").json()
    assert client.get(f"/api/sources/{zero}/documents/{docs[0]['id']}").status_code == 404
    assert client.get(f"/api/sources/{sid}/documents/..%2F..%2Fetc%2Fpasswd").status_code in (
        404,
        422,
    )


def test_request_id_is_echoed_or_generated(client: TestClient) -> None:
    assert (
        client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"]
        == "abc-123"
    )
    generated = client.get("/health", headers={"X-Request-ID": "bad id with spaces"}).headers[
        "x-request-id"
    ]
    assert generated != "bad id with spaces" and len(generated) == 32


def test_oversized_body_rejected(client: TestClient) -> None:
    r = client.post(
        "/api/search",
        content=b'{"query": "' + b"x" * 70_000 + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"


def test_admin_endpoint_absent_by_default(client: TestClient) -> None:
    sid = client.get("/api/sources").json()[0]["id"]
    assert client.post(f"/api/admin/sources/{sid}/index").status_code == 404


def test_admin_endpoint_requires_token(indexed: Any, settings_factory: Callable[..., Any]) -> None:
    indexed.settings = settings_factory(
        database_url=indexed.settings.database_url,
        allowed_source_roots=indexed.settings.allowed_source_roots,
        enable_admin_api=True,
        admin_api_token="a-very-long-admin-token",
    )
    with TestClient(create_app(indexed)) as c:
        url = f"/api/admin/sources/{indexed.test_source_id}/index"
        assert c.post(url).status_code == 401
        assert c.post(url, headers={"Authorization": "Bearer wrong-token-value"}).status_code == 401
        r = c.post(url, headers={"Authorization": "Bearer a-very-long-admin-token"})
        assert r.status_code == 200 and r.json()["unchanged"] == 8


class LeakyFailingLLM:
    """A provider whose internal error message contains a secret."""

    name = "leaky"
    model = "leaky"
    is_remote = True

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str:
        raise ProviderUnavailableError(
            "upstream said: invalid key xai-SUPERSECRET123456 at https://u:p@x"
        )

    def health(self) -> ProviderHealth:
        return ProviderHealth(False, "down")


def test_provider_errors_do_not_leak_secrets(indexed: Any) -> None:
    indexed.answers._llm = LeakyFailingLLM()
    with TestClient(create_app(indexed)) as c:
        r = c.post(
            "/api/ask",
            json={"question": "What port does the coordinator listen on for gRPC traffic?"},
        )
    assert r.status_code == 503
    assert "SUPERSECRET" not in r.text and "u:p@" not in r.text
    assert r.json()["error"]["code"] == "llm_provider_unavailable"


def test_unhandled_errors_return_generic_500(indexed: Any) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("internal detail /srv/secret/path")

    indexed.retrieval.search = boom
    with TestClient(create_app(indexed), raise_server_exceptions=False) as c:
        r = c.post("/api/search", json={"query": "x"})
    assert r.status_code == 500
    assert "secret" not in r.text and r.json()["error"]["code"] == "internal_error"


def test_missing_grok_key_fails_startup(settings_factory: Callable[..., Any], db_url: str) -> None:
    from groundediq.errors import ConfigurationError

    settings = settings_factory(database_url=db_url, llm_provider="grok", xai_api_key=None)
    with pytest.raises(ConfigurationError), TestClient(create_app(settings=settings)):
        pass
