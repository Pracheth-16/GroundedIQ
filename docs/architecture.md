# Architecture

GroundedIQ is a single Python package (`src/groundediq`) with three entry points that share
one composition root (`services.py`): the HTTP API, the MCP server and the CLI. Whatever
interface a request arrives through, it runs the same retrieval and answer code. A fourth
entry point, `groundediq worker`, runs indexing jobs; by default the API runs the same
worker in-process.

```mermaid
flowchart LR
    subgraph Operator["Operator-controlled inputs"]
        TOML["sources.toml<br/>(local paths, Git URLs)"]
        ENV[".env<br/>(allow-lists, GitHub policy,<br/>providers, limits, tokens)"]
    end

    subgraph Jobs["Background jobs"]
        REG["registration.py<br/>validate · policy · ls-remote"]
        Q[("index_jobs<br/>one active per source")]
        W["worker.py<br/>SKIP LOCKED claim · lease ·<br/>heartbeat · retry · cancel"]
        MAINT["maintenance.py<br/>purge · GC · cache eviction"]
    end

    subgraph Ingestion
        SCAN["paths.py<br/>safe directory scan"]
        GIT["git.py<br/>shallow clone (sources.toml)"]
        GH["github_fetch.py<br/>pinned IP · bare cache ·<br/>ls-tree / cat-file"]
        MD["markdown.py<br/>heading-aware chunks<br/>exact line ranges"]
        IDX["indexer.py<br/>staging revision → atomic publish,<br/>link unchanged, reuse embeddings"]
    end

    EMB["Embedding provider<br/>fastembed bge-small (384d)<br/>or hash (tests)"]
    DB[("PostgreSQL + pgvector<br/>sources · revisions · document versions ·<br/>chunks · jobs")]
    FS[("GKB_DATA_DIR<br/>git-mirrors · tmp")]

    subgraph Query["Query path"]
        RET["retrieval/service.py<br/>published revision only ·<br/>optional source scope"]
        GEN["generation/service.py<br/>threshold, prompt, JSON parse,<br/>citation validation, abstention"]
        REGY["llm/registry.py<br/>per-request provider, no fallback"]
        LLM["Ollama | Grok | Mock (tests)"]
    end

    subgraph Interfaces
        API["FastAPI"]
        MCP["MCP server (stdio, read-only)"]
        CLI["CLI"]
        UI["React UI"]
    end

    TOML --> IDX
    ENV --> REG
    UI -- HTTP --> API
    API --> REG --> Q
    Q --> W --> IDX
    API --> MAINT
    IDX --> SCAN
    IDX --> GIT --> SCAN
    IDX --> GH --> FS
    SCAN --> MD
    GH --> MD
    MD --> IDX
    IDX -- "embed chunks" --> EMB
    IDX -- "publish" --> DB
    RET -- "embed query" --> EMB
    RET -- "<=> / websearch_to_tsquery" --> DB
    GEN --> RET
    GEN --> REGY --> LLM
    API --> GEN
    MCP --> RET
    CLI --> IDX
    CLI --> GEN
    CLI --> W
    MAINT --> FS
```

## Components

| Module | Responsibility |
|---|---|
| `config.py` | Typed settings (pydantic-settings) with cross-field validation: overlap < chunk size, hybrid mode requires `HYBRID_ENABLED`, admin API requires a token, `DEFAULT_LLM_PROVIDER`/`LLM_PROVIDER` compatibility (conflict = error; `mock` not allowed as the production default), allowlist entries must be valid GitHub repositories. |
| `ingestion/sources.py` | Loads `sources.toml`; rejects absolute paths, paths outside `ALLOWED_SOURCE_ROOTS`, and Git URLs not in `ALLOWED_GIT_REPOSITORIES`. Syncs config sources into the DB and never touches API-registered ones (a name collision is an error). |
| `ingestion/paths.py` | Walks a source root without following symlinked directories, rejects files whose real path escapes the root, skips excluded directories, and enforces file/size limits. A limit breach fails the whole scan rather than truncating it. |
| `ingestion/git.py` | `sources.toml` Git sources: URL/ref validation, then a shallow single-branch clone into a temp dir with protocol restrictions, hooks disabled, submodules off and `core.symlinks=false`. |
| `ingestion/github.py` | GitHub URL parsing (canonical `https://github.com/owner/repo` only), ref and subdirectory grammar, access policy (disabled → allowlist → public → denied) and operator token lookup. |
| `ingestion/github_fetch.py` | `FetchGuard` (git version, DNS resolution, public-IP check, proxy refusal, `curloptResolve` pinning); `GitRunner` with hardened config; `RepoCache` (one bare repository per identity, config reset on every use, fetch-by-SHA with size/time watchdog); `BlobReader` over `git cat-file --batch`; `GitHubService` for resolve/check/snapshot. |
| `ingestion/snapshot.py` | Source-agnostic `Snapshot` of files (path, size, blob SHA, lazy text) that the indexer consumes, so local, Git and GitHub sources share one indexing path. |
| `ingestion/markdown.py` | Line-based parser for ATX/setext headings, fenced code and front matter. Chunks never cross sections and are runs of verbatim source lines, so line ranges are exact. Overlap is line-granular. |
| `ingestion/indexer.py` | Versioned incremental indexing (below). |
| `ingestion/jobs.py` | `JobQueue`: idempotent enqueue (one active job per source, enforced by a partial unique index), `FOR UPDATE SKIP LOCKED` claims with a lease, heartbeat, progress, cooperative cancel, backoff retry, shutdown release and stale-lease recovery. |
| `ingestion/worker.py` | Runs claimed jobs with a heartbeat thread, throttled progress, cancellation checks, error classification and retry decisions; periodic storage sweep. |
| `ingestion/registration.py` | `POST /api/sources/github` and refresh: validates and checks access **before** storing anything, creates the source (UUIDv5 of identity + subdirectory + ref) and enqueues a job. |
| `maintenance.py` | Purge of API sources, deferred file deletion (`storage_cleanup`), retention of superseded revisions, orphan cleanup, git cache TTL and size cap. |
| `storage.py` | `GKB_DATA_DIR` layout and free-space checks. |
| `embeddings/` | `EmbeddingProvider` protocol, fastembed implementation (bge-small-en-v1.5, 384d), deterministic hashing implementation, and vector validation (count, dimension, finiteness, L2 normalisation). |
| `retrieval/service.py` | Validates queries, refuses to mix embedding models, checks pgvector ≥ 0.8, typed source states, and runs cosine search or hybrid RRF restricted to chunks of published document versions (optionally one source). |
| `generation/` | Builds the prompt with evidence fenced as untrusted data, parses the model's JSON, validates citations against this request's retrieval results (and the requested source), verifies quotes, and abstains when evidence is weak. |
| `llm/` | `OllamaProvider`, `GrokProvider` (xAI Responses API, `store: false`), a deterministic `MockLLMProvider`, and `ProviderRegistry`, which builds providers lazily, caches them, and refuses unconfigured or non-selectable choices. No fallback chain. |
| `catalog.py` | Read-only source/document/chunk/job lookups for the API and MCP, always from the published revision. |
| `api/` | FastAPI app, schemas, pure-ASGI middleware for request IDs, access logs, body-size limit and request timeout, Host allowlist, client-header check on mutating endpoints, and error handlers that never leak internals. |
| `mcp_server.py` | MCP SDK v2 `MCPServer` with three read-only tools; logs go to stderr so stdout carries only JSON-RPC. |
| `evaluation/` | Dataset loader, metric functions, and a runner that reports retrieval, citation and abstention metrics separately. |

## Data model

```mermaid
erDiagram
    SOURCES ||--o{ INDEX_REVISIONS : has
    SOURCES |o--o| INDEX_REVISIONS : "published_revision_id"
    INDEX_REVISIONS ||--o{ REVISION_DOCUMENTS : links
    DOCUMENTS ||--o{ REVISION_DOCUMENTS : "linked by"
    SOURCES ||--o{ DOCUMENTS : "versions of files"
    DOCUMENTS ||--o{ CHUNKS : "split into"
    SOURCES ||--o{ INDEX_JOBS : has
    SOURCES {
        uuid id PK "uuid5(name) | uuid5(identity, subdir, ref)"
        text source_type "local | git | github"
        text origin "config | api"
        text name UK
        text repo_identity "github.com/owner/repo"
        text access_policy "allowlist | public"
        text validation_state "pending | valid | denied | invalid"
        uuid published_revision_id FK "the live index"
    }
    INDEX_REVISIONS {
        uuid id PK
        text status "staging | published | superseded | failed"
        text commit_sha
        text config_hash
        uuid job_id
    }
    REVISION_DOCUMENTS {
        uuid revision_id PK
        uuid document_id PK
        text relative_path "UNIQUE(revision_id, path)"
    }
    DOCUMENTS {
        uuid id PK "first version: = logical_id"
        uuid logical_id "uuid5(source_id, path): API document_id"
        text relative_path
        text content_hash "UNIQUE(source, path, content_hash, config_hash)"
        text index_config_hash "parser+chunking+embedding model"
        text git_blob_sha
    }
    CHUNKS {
        uuid id PK "uuid5(doc version, index, hash)"
        uuid document_id FK "ON DELETE CASCADE"
        int chunk_index
        text text "verbatim source lines"
        int start_line
        int end_line
        text embedding_model
        vector embedding "vector(384), HNSW cosine"
        tsvector search_tsv "generated, GIN"
    }
    INDEX_JOBS {
        uuid id PK
        text status "queued | running | succeeded | failed | cancelled"
        text phase
        jsonb progress
        int attempt
        timestamptz lease_expires_at
        timestamptz not_before "retry backoff"
        bool cancel_requested
        text error_code "sanitised"
    }
```

### Versioned index

- A **document row is an immutable version** of one file: `(source, path, content hash,
  config hash)`. Its chunks and embeddings belong to that version and never change.
- A **revision** is a set of links from paths to versions. Retrieval reads only versions
  linked to the source's `published_revision_id`.
- An indexing run computes a plan against the published revision:
  - files whose blob SHA (GitHub) or content hash (local/Git) is unchanged are **linked**,
    so their document and chunk IDs stay the same and nothing is re-embedded;
  - an identical earlier version of the same path (a revert) is linked;
  - the same content at another path (rename/copy) is a new version that **reuses** the
    donor's chunk text and vectors;
  - everything else is parsed and embedded;
  - files that fail keep their previous version (if any).
- If nothing changed and the commit is the same, the run is a no-op. If every file failed,
  nothing is published. Otherwise the staging revision is published in **one
  transaction** (`SELECT … FOR UPDATE` on the source; the old revision becomes
  `superseded`). Readers see either the old or the new revision, never a mix.
- `logical_id = uuid5(source, path)` is the stable document ID exposed by the API and MCP,
  and the first version of every document uses it as its primary key too. This is why
  migrating existing databases changes no IDs.
- Superseded revisions beyond `INDEX_RETAIN_PREVIOUS_REVISIONS`, and versions no
  revision links any more, are deleted after each publish and by the sweeper.

### Why it is structured this way

- **Deterministic UUIDv5 IDs.** The same corpus produces the same source and document IDs on
  every clean install, so the evaluation dataset can refer to documents as
  `source:path` and stay reproducible without an ID-mapping table.
- **`index_config_hash` on document versions.** Changing the chunk size, the parser version
  or the embedding model changes this hash, so the next run re-processes every document
  instead of serving a mix of old and new chunks.
- **`embedding_model` on every chunk.** Retrieval filters on the configured model ID and
  raises `EmbeddingModelMismatchError` if only other models' chunks exist. Vectors from
  different models are never compared.
- **Vector dimension fixed at migration time.** pgvector indexes need a fixed dimension.
  `/ready` compares the column's dimension with the configured provider.
- **Filtering inside the vector query, with iterative scans.** A source filter on an HNSW
  query can return too few rows when the source is a small part of the index. pgvector
  0.8's `hnsw.iterative_scan` (set per transaction, `relaxed_order` by default) keeps
  scanning until enough filtered rows are found, which is why ≥ 0.8 is required.
- **Relative paths only.** Machine-specific paths never reach the database or the API.
- **HNSW over IVFFlat.** No training step; works on an empty table.
- **Generated `tsvector` column.** Full-text data can't drift from the chunk text.
- **Bare git cache, no working tree.** Reading blobs straight from the object store avoids
  checkout-time behaviour (hooks, filters, symlinks) and keeps one compact copy per
  repository that later refreshes fetch into incrementally.

## Request flows

**`POST /api/ask`**
1. Middleware assigns or propagates `X-Request-ID`, checks the Host header, and enforces the body-size limit and timeout.
2. The provider is resolved first: an explicit `llm_provider` through the registry (unconfigured → `503 llm_provider_not_configured`), otherwise the default. Nothing has been retrieved or sent at this point.
3. `RetrievalService` validates the query, checks the source scope (`404 source_not_found`, `409 source_not_ready`) and embeds the query; pgvector returns the top-k chunks of published versions.
4. If there are no results, or the best similarity is below `RETRIEVAL_MIN_SCORE`, the answer is an abstention and **no model is called** (`llm_called: false`).
5. Otherwise evidence above the threshold (and, when scoped, only from that source) is fenced into the prompt and sent to the chosen provider. Provider errors are returned as-is with `details.provider`; there is no fallback.
6. The JSON reply is schema-validated. Citations are kept only if their `chunk_id` is in this request's results (and in the requested source), metadata is copied from the retrieval result, and quotes are checked as substrings of the chunk.
7. No verified citation means an abstention with reason `no_valid_citations`.

**`POST /api/sources/github`**
1. Client-header check, then URL/ref/subdirectory validation.
2. Policy evaluation; for the public branch, an anonymous `ls-remote` must succeed.
3. `FetchGuard` vets DNS and pins the connection; `ls-remote` resolves the ref to a SHA.
4. Only now is the source row created (or found, for an identical request) and a job enqueued; the response is `202` with the job ID.
5. The worker claims the job, fetches the commit into the cache under a cross-process repository lock, builds a snapshot from `ls-tree`, and runs the indexer with progress and cancellation callbacks.

**`groundediq index`** (config sources)
1. `sources.toml` is validated and synced. Sources removed from the file are disabled, not deleted.
2. For each enabled source: take the per-source advisory lock, then scan (or clone and scan).
3. If the scan fails, the source is marked `failed` and nothing else changes.
4. The versioned plan above runs; changed documents are embedded outside any transaction and the revision is published atomically.

## Concurrency and failure handling

- API endpoints are synchronous functions that FastAPI runs in its threadpool. The DB pool is bounded (`DB_POOL_SIZE`) and every statement has a server-side `statement_timeout`.
- Indexing a source holds a PostgreSQL advisory lock for that source; jobs additionally take one active job per source (unique index), and git caches are protected by a per-repository advisory lock, so two sources on the same repository never fetch into one cache at once.
- Workers hold a lease renewed by a heartbeat. An expired lease means the worker is presumed dead: `recover_stale` re-queues the job (or fails it once attempts are exhausted) and drops its staging revision under the source lock. Graceful shutdown releases the job without consuming an attempt.
- Cancellation is cooperative: the worker checks a flag between files and before publishing, and a cancelled run publishes nothing.
- Transient failures are retried with exponential backoff (`not_before`). A run that is only partially successful because of transient errors publishes what succeeded and retries the rest.
- Purge deletes database rows in one transaction and defers file deletion to `storage_cleanup`, so a failed `rm` is retried rather than leaving the database and disk inconsistent. Shared git caches are kept while any source still uses them.
- Each provider call has an explicit httpx timeout. A timeout maps to HTTP 504 and an unreachable provider to 503.
- The request-timeout middleware returns 504 to the client. A worker thread already running continues until its own DB or provider timeout fires; this is a documented limitation of thread-based cancellation.
- The MCP server runs blocking service calls through `anyio.to_thread.run_sync` so the stdio event loop stays responsive.
