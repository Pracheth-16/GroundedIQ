"""MCP protocol tests: spawn the real server over stdio and drive it with the SDK client."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from typing import Any

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client

from tests.conftest import REPO_ROOT

pytestmark = [pytest.mark.integration, pytest.mark.mcp]

EXPECTED_TOOLS = {"search_knowledge_base", "get_source", "list_sources"}
FORBIDDEN_WORDS = ("delete", "write", "ingest", "index", "shell", "exec", "file", "clone", "purge")


def _server_params(indexed: Any) -> StdioServerParameters:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "DATABASE_URL": indexed.settings.database_url,
        "EMBEDDING_PROVIDER": "hash",
        "EMBEDDING_DIMENSIONS": "384",
        "LLM_PROVIDER": "mock",
        "LOG_LEVEL": "WARNING",
        "ALLOWED_SOURCE_ROOTS": str(indexed.test_corpus.parent),
        # Explicit values override anything in the developer's .env (which the server
        # process also reads from its working directory).
        "HYBRID_ENABLED": "false",
        "RETRIEVAL_MODE": "semantic",
        "RETRIEVAL_TOP_K": "5",
        "RETRIEVAL_MAX_TOP_K": "20",
        "MAX_QUERY_CHARS": "1000",
        "MCP_MAX_SOURCE_CHARS": "20000",
        "LOG_FORMAT": "console",
    }
    return StdioServerParameters(
        command=sys.executable, args=["-m", "groundediq.mcp_server"], env=env, cwd=str(REPO_ROOT)
    )


def run_session(indexed: Any, body: Callable[[ClientSession], Any]) -> Any:
    async def main() -> Any:
        async with (
            stdio_client(_server_params(indexed)) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            return await body(session)

    return anyio.run(main)


def _structured(result: Any) -> dict[str, Any]:
    assert result.is_error is False, result.content
    if result.structured_content is not None:
        return dict(result.structured_content)
    return json.loads(result.content[0].text)


def test_tool_discovery_and_schemas(indexed: Any) -> None:
    async def body(session: ClientSession) -> Any:
        return await session.list_tools()

    tools = {t.name: t for t in run_session(indexed, body).tools}
    assert set(tools) == EXPECTED_TOOLS
    for name, tool in tools.items():
        assert tool.annotations is not None and tool.annotations.read_only_hint is True, name
        assert tool.annotations.destructive_hint is False
        assert not any(w in name for w in FORBIDDEN_WORDS)
    search = tools["search_knowledge_base"].input_schema
    assert search["required"] == ["query"]
    assert search["properties"]["query"]["maxLength"] == 1000
    assert search["properties"]["top_k"]["maximum"] == 20
    get_src = tools["get_source"].input_schema
    assert set(get_src["required"]) == {"kind", "id"}
    assert tools["search_knowledge_base"].output_schema is not None


def test_search_then_get_source(indexed: Any) -> None:
    async def body(session: ClientSession) -> Any:
        search = _structured(
            await session.call_tool(
                "search_knowledge_base", {"query": "coordinator gRPC port", "top_k": 3}
            )
        )
        hit = search["results"][0]
        chunk = _structured(
            await session.call_tool("get_source", {"kind": "chunk", "id": hit["chunk_id"]})
        )
        doc = _structured(
            await session.call_tool("get_source", {"kind": "document", "id": hit["document_id"]})
        )
        sources = _structured(await session.call_tool("list_sources", {}))
        return search, hit, chunk, doc, sources

    search, hit, chunk, doc, sources = run_session(indexed, body)
    assert len(search["results"]) == 3 and search["embedding_model"] == "hash-v1:384"
    assert hit["path"] == "configuration.md" and hit["start_line"] >= 1
    assert chunk["kind"] == "chunk" and chunk["chunks"][0]["id"] == hit["chunk_id"]
    assert chunk["chunks"][0]["text"] == hit["text"]
    assert chunk["document"]["id"] == hit["document_id"]
    assert doc["kind"] == "document" and doc["document"]["path"] == "configuration.md"
    assert len(doc["chunks"]) == doc["document"]["chunk_count"]
    assert sources["sources"][0]["name"] == "seed-docs"


def test_invalid_arguments_are_rejected(indexed: Any) -> None:
    async def body(session: ClientSession) -> Any:
        return [
            await session.call_tool("search_knowledge_base", {"query": ""}),
            await session.call_tool("search_knowledge_base", {"query": "x", "top_k": 500}),
            await session.call_tool("search_knowledge_base", {"query": "x" * 5000}),
            await session.call_tool(
                "search_knowledge_base", {"query": "x", "retrieval_mode": "hybrid"}
            ),
            await session.call_tool("get_source", {"kind": "file", "id": "/etc/passwd"}),
            await session.call_tool("get_source", {"kind": "chunk", "id": "../../etc/passwd"}),
            await session.call_tool(
                "get_source", {"kind": "chunk", "id": "00000000-0000-0000-0000-000000000000"}
            ),
        ]

    results = run_session(indexed, body)
    assert all(r.is_error for r in results)
    assert "Hybrid retrieval is disabled" in results[3].content[0].text
    assert "not found" in results[6].content[0].text.lower()


def test_unknown_tool_is_rejected(indexed: Any) -> None:
    async def body(session: ClientSession) -> Any:
        return await session.call_tool("read_file", {"path": "/etc/passwd"})

    result = run_session(indexed, body)
    assert result.is_error is True
