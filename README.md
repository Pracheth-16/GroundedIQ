# GroundedIQ: Grounded Knowledge Base (RAG + MCP)

A local-first knowledge base that indexes Markdown documentation from approved folders,
Git repositories and user-connected GitHub repositories into PostgreSQL + pgvector. It answers questions **only from
retrieved evidence**, returns **validated citations** down to the line range, and says
so explicitly when the evidence is insufficient. Retrieval is available through a
FastAPI HTTP API, a small React UI, and a standards-compliant **MCP server**, so AI
assistants can search the knowledge base too.

> Status: the backend, MCP server, UI and tests are implemented and were executed in the
> build environment (see [Verification status](#verification-status)). Live GitHub,
> Ollama and xAI calls were **not** made from the build environment; those paths are
> covered by local fakes (a local TLS git server, mock HTTP transports) and opt-in live
> tests you can run yourself.

---

## Contents
1. [Problem](#problem) · 2. [Features](#features) · 3. [Architecture](#architecture) ·
4. [Data model](#data-model) · 5. [Technology decisions](#technology-decisions) ·
6. [Prerequisites](#prerequisites) · 7. [Installation](#installation) ·
8. [Environment](#environment-setup) · 9. [Database](#database-startup-and-migrations) ·
10. [Ollama](#ollama-setup) · 11. [Grok (optional)](#optional-grok-setup) ·
12. [Choosing the model per request](#choosing-the-model-per-request) ·
13. [Sources](#source-configuration) · 14. [GitHub repositories](#connecting-github-repositories) ·
15. [Storage, jobs and cleanup](#storage-jobs-and-cleanup) · 16. [Ingestion](#ingestion) ·
17. [HTTP API](#http-api-examples) · 18. [MCP](#mcp-server) · 19. [Web UI](#web-ui) ·
20. [Testing](#testing) · 21. [Evaluation](#evaluation) · 22. [Security](#threat-model) ·
23. [Privacy](#privacy-and-data-flow) · 24. [Limitations](#limitations) ·
25. [Troubleshooting](#troubleshooting) · 26. [Future work](#future-improvements) ·
27. [Upgrading](#upgrading-from-010)

---

## Problem

Engineering knowledge lives in scattered Markdown files and repos. Keyword search misses
paraphrases. Plain LLM chat answers fluently whether or not the docs say anything, and
gives no way to check. GroundedIQ retrieves the relevant passages, constrains the model to
them, verifies every citation against what was actually retrieved, and declines to answer
when the evidence is weak.

## Features

- **Safe ingestion** of local Markdown (allow-listed roots, symlink-escape and traversal protection, size limits) and Git repositories (https allow-list, shallow clone, hooks/submodules disabled, commit SHA recorded).
- **Heading-aware chunking** with exact line ranges and line-granular overlap.
- **GitHub repositories on demand**: users connect a `https://github.com/owner/repo` URL (optional branch/tag/SHA and subdirectory) from the UI or API. Policy (allowlist / public-only), SSRF defences, IP pinning, no redirects, size/file limits; indexing runs as a background job with progress, cancel and retries.
- **Versioned, incremental indexing**: every run builds a staging revision and publishes it atomically. Unchanged files keep their document and chunk IDs (so citations stay valid) and renamed/copied files reuse embeddings. A failed, cancelled or partial run never replaces the last known-good index.
- **Semantic retrieval** with pgvector (cosine, HNSW), optionally **scoped to one source** (the filter is applied inside the vector query with pgvector 0.8 iterative scans, and citations from other sources are rejected). **Experimental hybrid** mode: vector + PostgreSQL full-text search fused with Reciprocal Rank Fusion.
- **Grounded answers**: a JSON contract, citations checked against this request's results, exact-quote verification, and explicit abstention.
- **Providers**: local embeddings (fastembed `BAAI/bge-small-en-v1.5`, 384d) and Ollama by default; xAI Grok (Responses API) as an opt-in; a deterministic mock for tests. Users can **choose Ollama or Grok per question**; the UI shows a cloud notice that must be acknowledged before Grok is used. No silent fallback between providers.
- **MCP server** (official SDK v2, stdio) with three read-only tools.
- **FastAPI** with request IDs, structured redacted logs, body and time limits, health and readiness checks, and OpenAPI docs.
- **React + TypeScript UI**: ask/search, model selector with cloud notice, source scope picker, citation cards, abstention state, source browser, GitHub connect form, live job progress, refresh/cancel/delete.
- **Evaluation**: a 32-case versioned dataset; Recall@k, MRR, citation correctness, grounding proxies and abstention, each reported separately.
- **Tests**: 333 backend tests (real PostgreSQL/pgvector, real MCP client-server, a local HTTPS git server for GitHub ingestion) and 22 UI tests (Vitest + Testing Library + MSW).

## Architecture

```mermaid
flowchart LR
    TOML["sources.toml + .env<br/>(operator-controlled)"] --> IDX
    UI["React UI"] --> API["FastAPI"]
    API -- "POST /api/sources/github<br/>(policy + validation)" --> JOBS[("index_jobs")]
    JOBS --> WORKER["Worker<br/>lease · heartbeat · retries"] --> IDX
    subgraph Ingestion
        IDX["Indexer<br/>staging revision → atomic publish"] --> SCAN["Safe scanner"]
        IDX --> GIT["Safe Git checkout"] --> SCAN
        IDX --> GH["GitHub fetcher<br/>pinned IP · bare cache · no checkout"]
        SCAN --> MD["Markdown chunker<br/>exact line ranges"] --> IDX
        GH --> MD
    end
    IDX -- embed --> EMB["Embeddings<br/>bge-small 384d"]
    IDX --> DB[("PostgreSQL + pgvector<br/>published revisions")]
    RET["Retrieval<br/>cosine | hybrid RRF<br/>optional source scope"] --> DB
    RET -- embed query --> EMB
    GEN["Grounded generation<br/>threshold · citation validation"] --> RET
    GEN --> LLM["Ollama | Grok<br/>(per request) · Mock (tests)"]
    API --> GEN
    MCP["MCP server (stdio, read-only)"] --> RET
    CLI["CLI"] --> IDX
```

See [docs/architecture.md](docs/architecture.md) for the module-by-module design, request
flows and failure handling.

## Data model

`sources` → `index_revisions` → `revision_documents` → `documents` (immutable versions)
→ `chunks`, plus `index_jobs` and `storage_cleanup` (UUID IDs, cascading FKs, UTC
timestamps).

| Table | Key columns |
|---|---|
| `sources` | `name` (unique), `source_type` (local/git/github), `origin` (config/api), `location`, `git_ref`, `subdirectory`, `repo_identity`, `access_policy` (allowlist/public), `validation_state`, `published_revision_id` (the live index), `last_indexed_revision`, `last_indexed_at`, `last_index_status` |
| `index_revisions` | `status` (staging/published/superseded/failed; at most one published per source), `commit_sha`, `config_hash`, `stats`, `job_id` |
| `revision_documents` | `(revision_id, document_id)`, `relative_path` (unique per revision) |
| `documents` | one row per *version*: `(source_id, relative_path, content_hash, index_config_hash)` unique, `logical_id` = UUIDv5(source, path), the stable document ID shown in the API and citations; `git_blob_sha`, `title`, `headings` |
| `chunks` | `(document_id, chunk_index)` unique, `text` (verbatim lines), `heading_context`, `start_line`, `end_line`, `content_hash`, `embedding_model`, `embedding vector(384)` (HNSW cosine), `search_tsv` (generated, GIN) |
| `index_jobs` | `status` (queued/running/succeeded/failed/cancelled; one active per source), `phase`, `progress`, `attempt`/`max_attempts`, lease, `cancel_requested`, `resolved_commit_sha`, `error_category`/`error_code`/`error_message` (sanitised) |
| `storage_cleanup` | deferred deletion of git caches and scratch directories, retried by the sweeper |

Retrieval only ever reads chunks of documents linked to a source's **published**
revision. Unchanged documents are linked into the next revision rather than copied, so
their document and chunk IDs never change.

The reasoning behind each choice (deterministic IDs, per-chunk model IDs, config hash,
HNSW, relative paths) is in [docs/architecture.md](docs/architecture.md#why-it-is-structured-this-way).

## Technology decisions

| Choice | Why | Alternatives considered |
|---|---|---|
| PostgreSQL + pgvector | One durable store for metadata, vectors and full-text; transactions across all three | Chroma/Qdrant (an extra service, and metadata consistency is harder); FAISS (no persistence or transactions) |
| HNSW, cosine | No training step; matches normalised embeddings | IVFFlat (needs data before index build) |
| fastembed + bge-small-en-v1.5 | CPU/ONNX, no PyTorch, 384d, MIT; query prefix handled | sentence-transformers (heavy torch dependency); hosted embeddings (privacy) |
| Ollama REST (`/api/chat`, `format` schema) | Local, documented, structured output | llama.cpp server; vLLM (GPU-oriented) |
| xAI Responses API (`/v1/responses`) | xAI's current recommended API; Chat Completions is labelled legacy | OpenAI SDK pointed at xAI (extra dependency) |
| MCP Python SDK 2.3 (`MCPServer`) | Official SDK; v2 renamed FastMCP to `MCPServer` | Standalone `fastmcp` package |
| SQLAlchemy 2 + Alembic + psycopg 3 | Typed ORM, real migrations, bound parameters | Raw SQL |
| RRF for hybrid | Rank-based, no score normalisation needed | Weighted score sum (scales incompatible) |
| uv | Fast, reproducible lockfile | pip-tools, Poetry |

API and version verification was done on **2026-10-10** against installed packages and
official docs. The details, and what could not be verified, are under
[Verification status](#verification-status).

## Prerequisites

- **uv** ≥ 0.11 (installs Python 3.12 automatically if needed): <https://docs.astral.sh/uv/>
- **Docker** with Compose v2 (for PostgreSQL + pgvector), *or* your own PostgreSQL ≥ 15 with the `vector` extension **≥ 0.8** available (the compose image `pgvector/pgvector:pg17` ships 0.8.x). With older pgvector, `/ready` reports `pgvector.ok: false` and searches fail with `503 pgvector_version_unsupported` rather than returning incomplete source-filtered results (source-scoped search relies on iterative HNSW scans).
- **git ≥ 2.37** (for Git/GitHub sources and their tests).
- **Node.js** ^20.19 or ≥ 22.12 (for the UI; required by Vite 8).
- **Ollama** (for local answers): <https://ollama.com>. Not needed if you use `DEFAULT_LLM_PROVIDER=mock`.
- No GPU required.

## Installation

```bash
git clone <your-fork-url> GroundedIQ && cd GroundedIQ
uv sync                       # creates .venv from uv.lock (Python 3.12, pinned deps)
cd frontend && npm ci && cd ..
```

## Environment setup

```bash
cp .env.example .env
```

Every variable is documented inline in [.env.example](.env.example). The values that
matter most:

| Variable | Default | Notes |
|---|---|---|
| `DEFAULT_LLM_PROVIDER` | `ollama` | provider used when a request doesn't choose one: `ollama`, `grok`, or `mock` (dev/test only). `LLM_PROVIDER` is the old name and still works |
| `OLLAMA_MODEL` | `llama3.2:3b` | any model you have pulled |
| `EMBEDDING_PROVIDER` | `fastembed` | `hash` is a lexical test embedder only |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `BAAI/bge-small-en-v1.5` / `384` | must agree with each other and with the DB column (checked) |
| `RETRIEVAL_MIN_SCORE` | `0.55` | **provisional for bge-small; calibrate it** (see [Evaluation](#evaluation)) |
| `ALLOWED_SOURCE_ROOTS` | `./seed_docs,./data/sources` | local sources must live inside these |
| `ALLOWED_GIT_REPOSITORIES` | empty | exact https URLs for `sources.toml` git sources |
| `ALLOWED_GITHUB_REPOSITORIES` / `ALLOW_PUBLIC_GITHUB_SOURCES` | empty / `false` | GitHub connections from the UI/API are **disabled** unless one is set |
| `GKB_DATA_DIR` | `./data/gkb` | git caches and scratch space for GitHub sources |
| `INDEX_WORKER_MODE` | `inprocess` | `inprocess`, `external` (`groundediq worker`) or `off` |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1,[::1]` | Host-header allowlist |

Run every command from the repository root: relative paths in `.env` and `sources.toml`
resolve against the working directory.

## Database startup and migrations

```bash
docker compose up -d db               # pgvector/pgvector:pg17 on 127.0.0.1:5432 (+ gkb_test DB)
uv run groundediq migrate             # alembic upgrade head
```

The migration enables the `vector` extension and creates the `vector(EMBEDDING_DIMENSIONS)`
column, an HNSW cosine index and a GIN full-text index.

**Running the API in Docker as well:** `docker compose up -d --build` builds the backend
image. The container runs migrations and then serves on `127.0.0.1:8000`. It reaches
Ollama on the host at `host.docker.internal`; see below.

## Ollama setup

```bash
ollama pull llama3.2:3b               # ~2 GB download, once
ollama serve                          # if the desktop app isn't already running it
curl http://localhost:11434/api/tags  # should list llama3.2:3b
```

- **Backend on the host** (`uv run groundediq-api`): the default `OLLAMA_BASE_URL=http://localhost:11434` works.
- **Backend in Docker, macOS (Docker Desktop):** `host.docker.internal` resolves to the host automatically; compose sets `OLLAMA_BASE_URL=http://host.docker.internal:11434`.
- **Backend in Docker, Linux:** compose maps `host.docker.internal` to the host gateway, but Ollama listens only on 127.0.0.1 by default. Start it with `OLLAMA_HOST=0.0.0.0 ollama serve` (or set it in the systemd unit) and make sure your firewall doesn't expose port 11434 publicly. Alternatively run the backend on the host.

Any pulled chat model works (`OLLAMA_MODEL=qwen2.5:3b`, etc.). Smaller models follow the
JSON and citation contract less reliably. When they fail, the validator turns the reply
into an abstention rather than an unsupported answer.

## Optional Grok setup

```bash
# .env  (never in .env.example or any committed file)
XAI_API_KEY=xai-...            # from https://console.x.ai
XAI_MODEL=grok-4.7             # check https://docs.x.ai for current model names
# optional: make Grok the default instead of only selectable per request
# DEFAULT_LLM_PROVIDER=grok
```

GroundedIQ calls `POST https://api.x.ai/v1/responses` with bearer auth and `store: false`.
**Your question and the retrieved evidence chunks are sent to xAI**; see
[Privacy](#privacy-and-data-flow). With a key set, Grok becomes selectable per request.
If Grok is the *default* and the key is missing, the API refuses to start; if Grok is only
*requested* without a key, that request fails with `503 llm_provider_not_configured`.
There is never an automatic fallback between providers.

## Choosing the model per request

`/api/info` lists the providers (`llm_providers`: name, model, `configured`, `is_remote`,
`is_default`, `selectable`). `/api/ask` accepts an optional `llm_provider`:

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "What port does the coordinator use?", "llm_provider": "ollama"}' | jq '{provider, model, llm_called}'
```

- Omitted or `null`: `DEFAULT_LLM_PROVIDER` answers.
- `"ollama"` / `"grok"`: that provider answers or the request fails (`503`, with
  `error.details.provider`). There is no fallback to the other provider.
- `"mock"` is rejected (`422`); it is never selectable per request.
- The provider is resolved **before** retrieval, so an unconfigured choice sends nothing
  anywhere.
- The response reports `provider`, `model`, `requested_provider` and `llm_called`
  (`false` when retrieval abstained and no model was contacted).

In the UI, the **Model** selector offers the server default, Ollama and Grok (disabled
when not configured). Whenever the answering provider is hosted, including a Grok
default, a notice explains what will be sent to xAI and **Ask** stays disabled until you
tick the acknowledgement (once per page load). *Search only* never calls a model.

## Source configuration

Sources are declared only by the operator, in [sources.toml](sources.toml):

```toml
[[sources]]
name = "seed-docs"            # a-z, 0-9, -, _ ; becomes a stable UUIDv5
type = "local"
path = "./seed_docs"          # relative, inside ALLOWED_SOURCE_ROOTS

[[sources]]
name = "upstream-docs"
type = "git"
url = "https://github.com/modelcontextprotocol/python-sdk"   # must be in ALLOWED_GIT_REPOSITORIES
ref = "main"
subdirectory = "docs"
enabled = false
```

- To index your own notes, put them (or a symlink to them) under `./data/sources/<name>`, add the target directory to `ALLOWED_SOURCE_ROOTS`, and add a `local` entry.
- **Private repos:** `export GKB_GIT_TOKEN_UPSTREAM_DOCS=<token>` (the variable name is `GKB_GIT_TOKEN_` + the uppercased source name). The token is passed to git via config environment variables, never in URLs or logs.
- Removing a source from the file **disables** it (hidden from retrieval). To delete its data: `uv run groundediq purge-source <name> --yes`.

## Connecting GitHub repositories

Users can connect GitHub repositories from the **Sources** tab or the API. It is **off by
default**; the operator enables it in `.env`:

```bash
# allow specific repositories (owner/repo or https://github.com/owner/repo, comma-separated)
ALLOWED_GITHUB_REPOSITORIES=acme/handbook,acme/runbooks
# and/or allow any repository that is publicly readable
ALLOW_PUBLIC_GITHUB_SOURCES=true
```

Policy, evaluated in this order: disabled → **allowlist** → **public** (only after an
anonymous `git ls-remote` proves the repository is public) → denied. An empty allowlist
never means "allow all".

**Private repositories** must be allowlisted and use an operator token in the server
environment. Users never enter tokens.

```bash
# fine-grained token with read-only "Contents" access to that one repository
export GKB_GITHUB_TOKEN_ACME__HANDBOOK=github_pat_...   # GKB_GITHUB_TOKEN_<OWNER>__<REPO>, uppercase, other chars -> _
```

The token reaches git only through `GIT_CONFIG_*` environment variables (an
`http.extraHeader`). It is never placed in URLs, remotes, the git config on disk, logs,
the database, API responses or the browser.

```bash
curl -s localhost:8000/api/sources/github \
  -H 'content-type: application/json' -H 'X-GroundedIQ-Client: cli' \
  -d '{"repository_url": "https://github.com/acme/handbook", "ref": "main", "subdirectory": "docs"}' | jq
# 202 {"source_id": "...", "job_id": "...", "resolved_commit_sha": "...", "job_status": "queued", ...}
# 200 for an identical repository/ref/subdirectory that is already registered (idempotent)
```

What happens:
1. **Validation before anything is stored:** the URL must be exactly
   `https://github.com/<owner>/<repo>` (no credentials, ports, query, fragments or
   lookalike hosts), the ref and subdirectory are syntax-checked, policy is applied, and the
   ref is resolved to a commit SHA with `git ls-remote`.
2. **Network security for every git call:** `github.com` is resolved and every address must
   be public (private, loopback, link-local, CGNAT, multicast, reserved, IPv4-mapped/6to4/
   Teredo are rejected). The connection is **pinned** to the vetted IP
   (`http.curloptResolve`), redirects are disabled, only `https` is allowed, proxies are
   refused unless `GITHUB_FETCH_ALLOW_PROXY=true`, and everything fails closed.
3. **Background job:** a worker claims the job (lease + heartbeat), fetches exactly that
   commit (`--depth=1`) into a persistent **bare cache**, and reads files with
   `git ls-tree`/`git cat-file`. There is no checkout, symlinks and submodules are skipped,
   and the per-file/file-count/total-size limits (`MAX_FILE_BYTES`, `MAX_FILES_PER_SOURCE`,
   `MAX_SOURCE_BYTES`, `MAX_REPO_BYTES`) are enforced while fetching and reading.
4. **Atomic publish:** the new revision becomes searchable only when complete. Any
   failure, cancellation or limit leaves the previous revision serving.

Refresh, cancel and delete:

```bash
curl -s -X POST localhost:8000/api/sources/<source_id>/refresh -H 'X-GroundedIQ-Client: cli'
curl -s localhost:8000/api/sources/<source_id>/jobs | jq '.[0] | {status, phase, progress, error_code}'
curl -s localhost:8000/api/jobs/<job_id> | jq
curl -s -X POST localhost:8000/api/jobs/<job_id>/cancel -H 'X-GroundedIQ-Client: cli'
curl -s -X DELETE localhost:8000/api/sources/<source_id> -H 'X-GroundedIQ-Client: cli'
```

- Refresh is idempotent: if a job is already queued or running, it is returned instead of
  a new one.
- Cancel is cooperative; a running job stops at its next checkpoint and publishes
  nothing.
- Delete removes the source, its revisions, documents and chunks in one transaction. It
  returns `409 source_busy` while a job is *running* (cancel first). The git cache is
  removed only when no other source uses the same repository; otherwise the response says
  `storage_cleanup: "shared_cache_retained"`. File deletion that fails is retried by the
  sweeper (`"pending"`).
- Sources from `sources.toml` cannot be deleted through the API (`403 source_not_deletable`),
  and syncing `sources.toml` never disables or removes API-registered sources.

Errors use the normal envelope with a stable `code`, for example
`github_sources_disabled`, `github_repository_not_allowed`, `invalid_repository_url`,
`invalid_ref`, `unsafe_subdirectory`, `repository_not_found_or_private`,
`repository_access_denied`, `git_ref_not_found`, `subdirectory_not_found`,
`repository_too_large`, `too_many_files`, `github_fetch_blocked`, `storage_insufficient`.
Job failures carry the same codes plus an `error_category` (`policy`, `validation`,
`limit_exceeded`, `storage`, `security`, `git`, `network`, `embedding`, `database`,
`scan`, `internal`). Transient failures (`repository_unreachable`, embedding or database
errors) are retried with exponential backoff (15 s, 30 s, … up to 5 min) until
`INDEX_JOB_MAX_ATTEMPTS`; while waiting the job is `queued` with phase `retry_wait`. If only
some files fail transiently, the files that worked are published and the retry picks up the
rest. If every file in a run fails, nothing is published. A job that finishes with some
files still unindexed is `succeeded` with `error_code: "partial"`, and those files keep
their previous versions.

**Mutating endpoints** (`POST /api/sources/github`, refresh, cancel, `DELETE`) require the
`X-GroundedIQ-Client` header (any short token such as `cli`). This forces a CORS
preflight from browsers, which blocks cross-site form posts. It is CSRF hardening, **not
authentication**: the API is still meant to run on loopback for a single user.

## Storage, jobs and cleanup

```
data/gkb/                  # GKB_DATA_DIR (each subdirectory overridable)
├── git-mirrors/           # one bare cache per repository: <sha256(identity)[:32]>.git
├── objects/               # reserved (chunk text and embeddings live in PostgreSQL)
├── tmp/                   # per-job scratch, removed after each job and by the sweeper
└── logs/                  # reserved (logs go to stderr)
```

- PostgreSQL holds all metadata, chunk text and embeddings; no extra copies of repository
  files are kept.
- Fetches refuse to start when free space is below `GKB_MIN_FREE_BYTES`.
- Caches idle longer than `GIT_CACHE_TTL_DAYS` are removed, and the total is capped at
  `GIT_CACHE_MAX_BYTES` (least recently used first, never one that is in use).
- Superseded revisions beyond `INDEX_RETAIN_PREVIOUS_REVISIONS` (default 0) and orphaned
  document versions are deleted after each successful publish and by the sweeper.

```bash
uv run groundediq jobs [--source NAME]   # recent jobs
uv run groundediq gc                     # storage sweep, dry run (prints what it would do)
uv run groundediq gc --apply             # do it
uv run groundediq worker                 # run jobs in a separate process (INDEX_WORKER_MODE=external)
uv run groundediq worker --once          # claim and run at most one job
```

With the default `INDEX_WORKER_MODE=inprocess`, the API runs one worker thread, plus a
periodic sweep every `STORAGE_SWEEP_INTERVAL_SECONDS`. Jobs are claimed with
`FOR UPDATE SKIP LOCKED`, so several workers can run safely. If a worker dies, its lease
expires and the job is retried, and leftover staging revisions are discarded. On a clean
shutdown the running job is released without using up an attempt. `/ready` reports the
worker state.

## Ingestion

```bash
uv run groundediq index                    # all enabled sources
uv run groundediq index --source seed-docs # one source
uv run groundediq status                   # counts, embedding model consistency
```

Example report (actual output, hash embedder):

```json
{"source_name": "seed-docs", "status": "success", "discovered": 8, "unchanged": 0,
 "added": 8, "changed": 0, "deleted": 0, "failed": 0, "chunks_written": 48}
```

Re-running reports `"unchanged": 8` and publishes nothing new. A missing or unreadable
root reports `"status": "failed"` and changes nothing. A single undecodable file reports
`"partial"` and keeps that file's previous version. Each successful run publishes one new
index revision atomically; the report includes `revision_id`, `published` and
`chunks_reused` (embeddings reused for renamed or copied files).

**Changing the embedding model:** set the new `EMBEDDING_MODEL`. If the dimension changes,
you also need a fresh database or a new migration. Then run `groundediq index`: the
`index_config_hash` changes, so every document is re-embedded. Until then, queries refuse
to mix models (`409 embedding_model_mismatch`) and `/ready` reports `reindex_required`.

## HTTP API examples

Start it with `uv run groundediq-api`. OpenAPI docs are at <http://127.0.0.1:8000/docs>.

```bash
curl -s localhost:8000/health
curl -s localhost:8000/ready | jq
curl -s localhost:8000/api/info | jq

curl -s localhost:8000/api/search -H 'content-type: application/json' \
  -d '{"query": "coordinator gRPC port", "top_k": 3}' | jq '.results[] | {path, start_line, end_line, similarity}'

# scoped to one source (404 source_not_found / 409 source_not_ready if it can't be queried)
curl -s localhost:8000/api/search -H 'content-type: application/json' \
  -d '{"query": "coordinator gRPC port", "source_id": "<source_id>"}' | jq '{source_id, index_commit_sha, n: (.results|length)}'

curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "How long is the coordinator leader lease valid?"}' | jq '{answer, insufficient_evidence, citations}'

curl -s localhost:8000/api/sources | jq
curl -s localhost:8000/api/sources/<source_id>/documents | jq
curl -s localhost:8000/api/sources/<source_id>/documents/<document_id> | jq
```

`/api/ask` response shape (abridged; values illustrative):

```json
{
  "answer": "…",
  "insufficient_evidence": false,
  "abstention_reason": null,
  "citations": [{
    "chunk_id": "e3c87bb5-…", "document_id": "6f6ad595-…", "source_id": "fe3c53ce-…",
    "path": "architecture.md", "start_line": 19, "end_line": 25,
    "heading_context": "Tessera Architecture > Leader election",
    "quoted_evidence": "Coordinators elect a leader using a lease row in the Ledger database.",
    "quote_verified": true
  }],
  "top_similarity": 0.28, "min_score": 0.22, "provider": "ollama", "model": "llama3.2:3b",
  "grounding": {"citations_proposed": 1, "citations_valid": 1, "rejected": [], "ignored_fields": []},
  "evidence": [ … ]
}
```

Errors always look like `{"error": {"code": "...", "message": "...", "request_id": "...", "details": {...}}}`
(`details` is optional, e.g. `{"provider": "grok"}`), and every response carries an
`X-Request-ID` header that also appears in the logs. Requests whose `Host` header is not in
`ALLOWED_HOSTS` get `400`.

Endpoint summary (all previous endpoints and fields are unchanged; new response fields are
additive):

| Method | Path | Notes |
|---|---|---|
| GET | `/health`, `/ready`, `/api/info` | `/ready` adds `pgvector` and `worker`; `/api/info` adds `default_llm_provider`, `llm_providers`, `github`, `index_worker_mode` |
| POST | `/api/search`, `/api/ask` | optional `source_id`; `/api/ask` optional `llm_provider` |
| GET | `/api/sources`, `/api/sources/{id}` | adds `origin`, `repository`, `query_state`, `published_revision`, `latest_job`, … |
| GET | `/api/sources/{id}/documents[/{document_id}]` | published revision only |
| POST | `/api/sources/github` | header required; 202 new, 200 existing |
| POST | `/api/sources/{id}/refresh` | header required; API sources only |
| DELETE | `/api/sources/{id}` | header required; API sources only |
| GET | `/api/sources/{id}/jobs`, `/api/jobs/{id}` | job status and progress |
| POST | `/api/jobs/{id}/cancel` | header required |

The optional admin endpoint `POST /api/admin/sources/{source_id}/index` exists only with
`ENABLE_ADMIN_API=true`. It requires `Authorization: Bearer $ADMIN_API_TOKEN` and accepts
only already-configured source IDs.

## MCP server

```bash
uv run groundediq-mcp     # stdio transport; logs on stderr
```

| Tool | Input | Output |
|---|---|---|
| `search_knowledge_base` | `query` (1–1000 chars), `top_k` (1–20, default 5), `source_id?` (UUID), `retrieval_mode?` (`semantic`/`hybrid`) | ranked chunks: IDs, source, relative path, headings, line range, `similarity` (cosine), `score`, text |
| `get_source` | `kind` (`document` \| `chunk`), `id` (UUID) | source + document metadata and the chunk(s), size-limited |
| `list_sources` | none | configured sources with index status |

All three are annotated read-only. There is no filesystem, shell, Git, ingestion or
deletion tool, and **MCP cannot connect GitHub repositories**: GitHub sources are added only
through the HTTP API/UI by a user, and appear in MCP results once published (`search` and
`get_source` see only published revisions).

**Client configuration (Claude Desktop):** see
[examples/mcp/claude_desktop_config.json](examples/mcp/claude_desktop_config.json) and
[examples/mcp/README.md](examples/mcp/README.md):

```json
{"mcpServers": {"groundediq": {"command": "uv",
  "args": ["--directory", "/ABSOLUTE/PATH/TO/GroundedIQ", "run", "groundediq-mcp"]}}}
```

**Inspector:** `npx @modelcontextprotocol/inspector uv --directory "$(pwd)" run groundediq-mcp`

## Web UI

```bash
cd frontend
cp .env.example .env        # VITE_API_BASE_URL=http://127.0.0.1:8000
npm run dev                 # http://127.0.0.1:5173
```

- **Ask tab:** choose the model (server default, Ollama, Grok) and the source scope, then
  *Ask* or *Search only*. A hosted model shows the cloud notice first (see
  [Choosing the model](#choosing-the-model-per-request)). Each answer states which
  provider answered or that no model was called. Click a citation to open the document
  with that chunk highlighted.
- **Sources tab:** connect a GitHub repository (when the server allows it), see each
  source's state (`ready`, `not indexed yet`, `indexing`, `validation failed`, `disabled`),
  its published commit and the latest job's phase and progress. Refresh, cancel or delete
  (with inline confirmation) apply to API-connected sources. Status refreshes every 2 s
  while a job is active and stops polling when none are.

All document text is rendered as plain text. The UI never handles tokens or API keys.

## Testing

```bash
uv run pytest tests/unit                      # no external services; ~1 s
docker compose up -d db                       # creates gkb_test too
export TEST_DATABASE_URL=postgresql+psycopg://gkb:gkb_dev_password@localhost:5432/gkb_test
uv run pytest                                 # unit + integration + MCP
uv run pytest -m mcp                          # MCP client-server tests only
uv run ruff check . && uv run ruff format --check .
uv run mypy                                   # strict mode
cd frontend && npm test                       # Vitest + Testing Library + MSW (no network)
cd frontend && npm run build                  # tsc + vite build
```

GitHub ingestion tests run against a **local HTTPS smart-HTTP git server** started by the
test suite (self-signed certificate, a private repository with a token, a redirecting
server). Network-policy checks are exercised through an injected resolver. Nothing
contacts github.com.

**Live tests (opt-in, skipped by default):**

```bash
GKB_LIVE_GITHUB=1 uv run pytest -m live_github   # ls-remote + shallow fetch of one public repo from github.com
GKB_LIVE_OLLAMA=1 uv run pytest -m live_ollama   # one /api/chat call to your local Ollama
GKB_LIVE_GROK=1   uv run pytest -m live_grok     # one xAI request; needs XAI_API_KEY; sends a test prompt to xAI
```

Integration tests **drop and recreate the `public` schema** of `TEST_DATABASE_URL`, so
never point it at real data. If unset, they are skipped (with a reason) rather than
faked. `TEST_DATABASE_URL` is also read from `.env`. No test needs internet access, a Grok
key or Ollama: generation tests use the mock provider, and HTTP providers are tested with
`httpx.MockTransport`.

Coverage highlights:
- **parsing**: headings, fences, setext, exact line ranges, overlap, long lines
- **path traversal, symlink escape, Git URL/ref validation**, and a real `file://` clone with hooks and symlinks
- **incremental indexing**: unchanged, changed, added and deleted documents, empty source vs failed scan, embedding failure, config change, concurrent lock
- **retrieval**: score semantics, filters, bounds, model mismatch, hybrid RRF
- **citations and abstention**: fabricated IDs, misquotes, invalid JSON, injected `tool_call`
- **API**: validation, 404s, request IDs, 413, secret-free errors, admin token, startup failure without a Grok key, Host allowlist, client header
- **MCP**: tool discovery and schemas, search → get_source round-trip, invalid arguments, unknown tool
- **provider selection**: per-request choice, no fallback, mock not selectable, unconfigured Grok, `LLM_PROVIDER` compatibility and conflicts
- **GitHub**: URL/ref/subdirectory validation, policy precedence, private-IP/mapped-address rejection, IP pinning, redirects refused, proxy refusal, token never on disk or in errors, limits, symlinks/submodules, idempotent registration, refresh reuse, rename reuse, failure keeps the published index
- **jobs and storage**: lease expiry recovery, retries, cancellation, shutdown release, purge with shared caches, GC, migrations 0002/0003 with data preserved
- **UI**: cloud notice gating, provider and source scope requests, job polling start/stop, refresh/cancel/delete with confirmation, error envelopes, plain-text rendering

## Evaluation

```bash
uv run groundediq eval --modes semantic --with-answers
HYBRID_ENABLED=true uv run groundediq eval --modes semantic,hybrid --k 5 --with-answers
```

The dataset has 32 cases (24 answerable, 8 unanswerable, including lexical distractors).
Metrics, definitions and calibration are in [docs/evaluation.md](docs/evaluation.md).

**Measured reference run (2026-10-10), hash embedder + mock LLM.** This measures the
pipeline only; it is not neural retrieval or LLM quality:

| mode | Recall@5 | MRR | citation ref. correct | quotes verified | abstention acc. |
|---|---|---|---|---|---|
| semantic | 0.938 | 0.906 | 1.000 | 1.000 | 0.875 |
| hybrid | 0.938 | 0.948 | 1.000 | 1.000 | 0.875 |

**Re-run after the versioned-index changes (2026-10-14), same configuration:** all 32
per-case results are identical in both modes, and so are all the metrics above. (One
reported mean, `mean_top1_similarity_answerable`, is now printed with more decimal places:
0.28095654 instead of 0.2809565.)

**bge-small-en-v1.5, retrieval only (your run, 2026-10-10, PostgreSQL 17.11, pgvector
0.8.7), not re-run here:** Recall@5 0.917, hit rate 0.958, MRR 0.958. At the configured
`RETRIEVAL_MIN_SCORE=0.55`, threshold abstention accuracy is 0.781: 7 of 8 unanswerable
questions scored above 0.55, so only one would abstain on similarity alone. The dataset-fitted
threshold is **0.783** (balanced accuracy 0.875, optimistic because it was fitted on the
same 32 cases); at that value 6 of 24 answerable questions would also be refused. The threshold is **unchanged at 0.55** in this release, since changing it
needs your separate approval; see [docs/evaluation.md](docs/evaluation.md#bge-small-en-v15-measured-run).
Ollama/Grok answer quality has not been measured.

## Threat model

See [SECURITY.md](SECURITY.md). In short:
- documents and model output are untrusted data
- there is no tool-execution path
- delimiters inside evidence are escaped
- MCP tools are read-only
- sources come only from operator allow-lists, and clients address content only by UUID
- Git runs with hooks, submodules and symlinks disabled
- inputs, time and resources are bounded
- logs and errors are redacted
- everything binds to localhost; the Host header is allowlisted
- GitHub connections are off unless the operator sets an allowlist or the public flag; every git connection is pinned to a vetted public IP with redirects, proxies and non-https protocols refused
- repository tokens come only from the operator environment and never touch URLs, disk config, logs, the DB or responses
- mutating endpoints require a custom header (CSRF hardening, not auth)
- failed, cancelled or partial indexing never replaces the published index

Known gaps: no API authentication or rate limiting, and connecting a public repository
means indexing third-party content that may contain prompt-injection text (it is treated
as untrusted data like any other document).

## Privacy and data flow

| Path | Data | Leaves the machine? |
|---|---|---|
| Indexing | file text → local embedding model → local Postgres | No (except the one-time model weight download from Hugging Face) |
| Search | query → local embedding → Postgres | No |
| Ask with Ollama / mock | question + evidence → local process | No |
| Ask with Grok | system prompt, question, evidence chunk IDs/paths/line ranges/headings/text (≤ ~12k chars), sent with `store: false` | **Yes, to xAI** |
| Ask that abstains on retrieval | nothing sent to any LLM | No |
| Connecting / refreshing a GitHub repository | `git ls-remote` and a shallow fetch of one commit from github.com (with the operator token for allowlisted private repositories) | **Yes, requests to github.com** (no repository content is sent anywhere else) |

## Limitations

- The neural embedding model, Ollama, xAI and live github.com were **not executed** in the build environment; see [Verification status](#verification-status).
- `RETRIEVAL_MIN_SCORE=0.55` for bge-small is provisional; your measured run suggests ≈ 0.78 (fitted on the evaluation set itself).
- Grounding metrics are lexical proxies. A valid citation proves the chunk is real and retrieved, not that it supports every claim.
- The evaluation set is small (32 cases) and drawn from one synthetic corpus. The threshold was fitted on the same data.
- Markdown parser: ATX/setext headings, fenced code and front matter. Indented code blocks and HTML blocks are treated as plain text. Tables and lists are chunked by lines.
- No API auth, rate limiting or per-document ACLs (local single-user design).
- When the request timeout fires, the client gets a 504 but the worker thread runs until its DB or LLM timeout ends it.
- `sources.toml` git sources still use a shallow clone per run (unchanged). GitHub sources use the persistent bare cache and enforce the repository size limit during the fetch.
- GitHub support is github.com over HTTPS only (no GitHub Enterprise, SSH, LFS objects or submodules). Browser-supplied tokens are deliberately not supported.
- One in-process worker indexes one job at a time; run `groundediq worker` processes for more parallelism.
- Each published revision of a GitHub source is a whole commit; a partial run (some files failed) publishes that commit with the failed files at their previous versions.
- Docker images and compose were syntax-checked (`docker compose config`) but **not built or run** here (Docker Hub was unreachable).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/ready` → `vector_dimensions.ok: false` | `EMBEDDING_DIMENSIONS` differs from the DB column. Use a fresh DB (`docker compose down -v`), migrate, re-index. |
| `409 embedding_model_mismatch` / `reindex_required` | You changed the embedding model; run `uv run groundediq index`. |
| `503 llm_provider_unavailable`: "Ollama is not reachable" | Start `ollama serve`; in Docker on Linux see [Ollama setup](#ollama-setup). |
| "Ollama model … is not available" | `ollama pull <OLLAMA_MODEL>` |
| API refuses to start: "XAI_API_KEY is not configured" | Grok is the default provider but has no key: set `XAI_API_KEY`, or set `DEFAULT_LLM_PROVIDER=ollama`. |
| "embedding model could not be loaded" | First use downloads ~67 MB from Hugging Face; check network/proxy and `EMBEDDING_CACHE_DIR`. |
| Every answer abstains with `low_similarity` | The threshold is too high for your model; calibrate it with `groundediq eval`. |
| Answers abstain with `no_valid_citations` | The model didn't produce exact quotes or valid IDs. Try a larger Ollama model. Check `grounding.rejected` in the response. |
| `index` says `failed: source root not accessible` | Path typo, or the directory isn't inside `ALLOWED_SOURCE_ROOTS`. |
| UI shows "Cannot reach the API" | Is the API running? Does `VITE_API_BASE_URL` match? Is the UI origin in `CORS_ORIGINS`? |
| Integration tests skipped | Set `TEST_DATABASE_URL` (env or `.env`). |
| `/ready` shows `pgvector.ok: false`; searches return `503 pgvector_version_unsupported` | Upgrade the extension to ≥ 0.8 (`ALTER EXTENSION vector UPDATE;` after installing the new package) or use the compose image. |
| `403 github_sources_disabled` | Set `ALLOWED_GITHUB_REPOSITORIES` or `ALLOW_PUBLIC_GITHUB_SOURCES=true` and restart the API. |
| `403 github_repository_not_allowed` | Add the repository to `ALLOWED_GITHUB_REPOSITORIES` (or enable public sources for public repos). |
| `404 repository_not_found_or_private` | Typo, or a private repository that is not allowlisted or has no `GKB_GITHUB_TOKEN_<OWNER>__<REPO>` token. |
| `503 github_fetch_blocked` | DNS returned a non-public address, git is older than 2.37, or a proxy is configured (set `GITHUB_FETCH_ALLOW_PROXY=true` only if you must use one). |
| `507 storage_insufficient` | Free disk space or lower `GKB_MIN_FREE_BYTES`; run `groundediq gc --apply`. |
| Job stays `queued` | `INDEX_WORKER_MODE` is `external` or `off`; run `uv run groundediq worker`, or check `/ready` → `worker`. Retrying jobs wait in phase `retry_wait`. |
| `403 client_header_required` | Send `X-GroundedIQ-Client: <anything>` on POST/DELETE source and job endpoints. |
| `400 Invalid host header` | Add the hostname you use to `ALLOWED_HOSTS`. |
| `503 llm_provider_not_configured` | You picked Grok without `XAI_API_KEY`; set it or choose Ollama. |

## Future improvements

- Measure bge-small + Ollama and replace the provisional threshold with a calibrated value from a held-out split.
- An LLM-as-judge faithfulness metric and a larger, harder evaluation set with per-category reports.
- An optional cross-encoder reranker, only if it measurably improves MRR.
- Streaming answers; MCP streamable-HTTP transport with authentication.
- API authentication, rate limiting, per-source ACLs.
- Move `sources.toml` git sources onto the GitHub bare-cache fetcher.
- Per-user GitHub OAuth (deliberately deferred: tokens currently come only from the operator).

## Verification status

**2026-10-14 (this release)**, build environment: Linux, Python 3.12, PostgreSQL 16.15
with pgvector 0.8.6, git 2.43, Node 22.22, npm 10.9.

| Item | Status |
|---|---|
| Ruff lint + format check | ✅ passed |
| mypy `--strict` (50 source files) | ✅ no issues |
| Backend suite (unit + PostgreSQL/pgvector integration + MCP over stdio + GitHub ingestion against a local HTTPS git server) | ✅ 333 passed, 4 skipped (3 opt-in live tests; 1 permission test skipped because tests ran as root) |
| Clean-room install from the delivered file set (`uv lock --check`, `uv sync --frozen`, full suite, `npm ci`, UI tests, build) | ✅ same results |
| Migrations 0001 → 0003 on existing data (IDs preserved, search results identical), and guarded downgrades | ✅ tested |
| UI tests (Vitest 4.1 + Testing Library + MSW) | ✅ 22 passed |
| Frontend `tsc` + `vite build` | ✅ passed |
| Live API + built UI in headless Chromium (default provider, unconfigured Grok disabled, scoped search, GitHub form validation; only localhost contacted) | ✅ passed |
| API hardening probes against the live process (missing client header, bad Host, unconfigured Grok, `mock` per request, credentials in URL, deleting a config source, unknown source scope, no secrets in logs) | ✅ expected errors |
| Evaluation re-run (hash embedder + mock LLM) vs the 2026-10-10 reference | ✅ identical per-case results |
| `docker compose config` | ✅ valid |
| Docker image build / compose up | ❌ not run (no Docker daemon in the build environment) |
| Live github.com requests | ❌ not run (needs your go-ahead; `GKB_LIVE_GITHUB=1 uv run pytest -m live_github`) |
| Ollama / xAI live calls | ❌ not run (no Ollama here; no live xAI requests by design) |
| fastembed bge-small inference | ❌ not run here; your own run on 2026-10-10 is recorded in [docs/evaluation.md](docs/evaluation.md) |

This table replaces the 2026-10-10 one for the initial release (167 tests, clean-room
install, Chromium smoke test, demo script). Everything those runs covered is still part of
the suites above.

## Upgrading from 0.1.0

1. Back up the database (`pg_dump`), then `uv sync` and `cd frontend && npm install`.
2. Make sure the `vector` extension is ≥ 0.8 (`SELECT extversion FROM pg_extension WHERE extname='vector';`).
3. `uv run groundediq migrate`. Migrations 0002 and 0003 are additive. Existing sources
   get one published revision containing their current documents, and every existing
   document and chunk ID is unchanged, so saved citations and evaluation IDs stay valid.
   Downgrading below 0003/0002 refuses to delete data unless
   `GKB_ALLOW_DESTRUCTIVE_DOWNGRADE=1` is set.
4. Configuration is backward compatible: `LLM_PROVIDER` still sets the default provider,
   all previous API fields are unchanged, and GitHub connections stay off until you enable
   them.
5. Add the new variables you need from `.env.example` (`DEFAULT_LLM_PROVIDER`, the GitHub
   policy, `GKB_DATA_DIR`, `ALLOWED_HOSTS` if you access the API under another hostname).

## License

MIT. See [LICENSE](LICENSE).
