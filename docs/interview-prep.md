# Interview Preparation

Short, technically accurate answers grounded in this codebase. Each answer names the
file to open if an interviewer wants to see the code.

## Elevator pitch (30 seconds)

"GroundedIQ is a local-first RAG system. It indexes Markdown from approved folders and Git
repos into PostgreSQL with pgvector, retrieves evidence by cosine similarity, and has a
local LLM answer only from that evidence, with citations that are validated against the
retrieved chunks. If the evidence is weak it says so instead of guessing. The same
retrieval service is exposed through a FastAPI API, a React UI and an MCP server, so AI
assistants can search the knowledge base through a standard protocol. It has 167
automated tests, including real PostgreSQL and real MCP client tests."

## RAG architecture

**Q: Walk me through what happens when someone asks a question.**
The question is validated and embedded with the same model used for the chunks. pgvector
returns the top-k chunks by cosine distance. If the best similarity is under a calibrated
threshold we abstain without calling the LLM. Otherwise the evidence is put in the prompt,
fenced as untrusted data, and the model must return JSON with an answer and citations
(chunk ID plus exact quote). We keep only citations whose chunk ID was in this request's
results and whose quote is literally in the chunk. No valid citation means an abstention.
(`generation/service.py`)

**Q: Why RAG instead of fine-tuning?**
The documents change. RAG picks up an edit at the next `index` run, makes it possible to
cite the exact source, and keeps private data out of model weights. Fine-tuning changes
style or behaviour. It isn't a reliable way to store facts, and it gives no provenance.

**Q: Does RAG eliminate hallucinations?**
No. It lowers the odds and makes answers checkable. The model can still misread or
over-generalise a correct chunk. That's why the system validates citations, shows the
quotes, and measures grounding separately in evaluation.

## Chunking and overlap

**Q: How do you chunk?**
Heading-aware. The parser splits the file into sections by heading and never lets a chunk
cross a section, so each chunk has one heading path, such as "Configuration > Worker
settings". Within a section it packs whole paragraphs, falling back to lines, up to 800
characters. Chunks are verbatim runs of source lines, so start and end line numbers are
exact. (`ingestion/markdown.py`)

**Q: Why overlap, and why line-granular?**
Overlap means a fact that straddles a boundary still appears whole in at least one chunk.
I take whole trailing lines (up to 120 chars) rather than raw characters so line ranges
stay exact and quotes stay verifiable. The trade-off is some duplicated text and slightly
larger storage.

**Q: What's the risk of chunks that are too big or too small?**
Too big: the embedding averages several topics, so it's less specific, and the prompt
fills up with irrelevant text. Too small: chunks lose context ("it defaults to 30" —
*what* does?). Prepending the heading path to the embedding input helps small chunks.

## Embeddings, dimensions and cosine similarity

**Q: Which embedding model and why?**
`BAAI/bge-small-en-v1.5` through fastembed: 384 dimensions, MIT licence, roughly 67 MB of
quantised ONNX weights. It runs on CPU without PyTorch. It uses a query instruction
prefix, which fastembed's `query_embed` applies, while passages are embedded plainly.
(`embeddings/fastembed_provider.py`)

**Q: What does the dimension constrain?**
The pgvector column is `vector(384)`, and the HNSW index needs a fixed dimension. A
model with a different dimension needs a new column or migration and a full re-index.
The app checks the column against config at `/ready`, and every chunk stores its
`embedding_model`, so vectors from different models are never compared.

**Q: Explain cosine similarity and how it maps to pgvector.**
cos(a, b) = a·b / (|a||b|): the angle between vectors, independent of length. pgvector's
`<=>` operator returns cosine *distance* = 1 − cosine similarity. I report
`similarity = 1 − distance` and build the HNSW index with `vector_cosine_ops` so the index
and the operator agree. Vectors are L2-normalised, so cosine equals the dot product.

**Q: Why is the threshold configurable rather than fixed?**
Similarity scales differ by model. bge scores and my hashing test embedder's scores live
in different ranges, so a universal value would be meaningless. The eval command reports
mean top-1 similarity for answerable and unanswerable questions and a fitted threshold. I
calibrate from that, and I note it's fitted on the same data, so it's optimistic.

## Semantic vs hybrid retrieval

**Q: What is your hybrid mode?**
Two ranked lists: vector similarity, and PostgreSQL full-text search
(`websearch_to_tsquery` over a generated `tsvector` column with a GIN index). They're
combined with Reciprocal Rank Fusion: score = Σ 1/(60 + rank). (`retrieval/service.py`)

**Q: Why RRF instead of adding the scores?**
Cosine similarity and `ts_rank_cd` are on incompatible scales, and adding them would let
one dominate arbitrarily. RRF only uses ranks, needs no normalisation, and is robust.
Abstention still uses cosine similarity so the threshold has one meaning.

**Q: Is hybrid better?**
On my 24 answerable questions, with the lexical test embedder, MRR went from 0.906 to
0.948 with the same recall. That's a small difference on a small dataset, and not with the
neural model. It's experimental and off by default. Hybrid usually helps with exact tokens
like error codes (`COORDINATOR_UNAVAILABLE`) or config names, but I'd need to measure it.

## Metrics

**Q: Define Recall@k and MRR.**
Recall@k: the fraction of a question's relevant documents that appear among the top-k
results, averaged over questions. MRR: the average of 1/rank of the first relevant result
(0 if none). Recall measures coverage; MRR rewards putting a relevant hit first. I judge
relevance at the document level. (`evaluation/metrics.py`)

**Q: How do you evaluate the answers themselves?**
Separately from retrieval:
- citation referential correctness: the cited chunk exists and its metadata matches the DB
- quote verification
- whether citations come from an expected document
- whether expected key facts appear in the cited chunks and in the answer
- abstention accuracy on unanswerable questions

These are lexical proxies. A real judgement of faithfulness would need human review or
an LLM judge, which I list as future work.

## Citation validation and grounding

**Q: How do you stop the model inventing citations?**
The model only supplies a chunk ID and a quote. I accept the ID only if it was in this
request's retrieval results. Path, document and line numbers are copied from the DB row,
never from the model. A quote is shown only if it's an exact substring (whitespace
normalised). A test sends a model reply with `"path": "/etc/shadow"` and checks it's
ignored.

**Q: Is a valid citation proof the answer is right?**
No. It proves the cited text is real and was retrieved. Whether the text supports the
claim is a separate question, measured in the evaluation as "key facts in cited chunks".

## MCP

**Q: What is MCP and why use it here?**
The Model Context Protocol is a JSON-RPC-based standard that lets AI clients discover and
call tools exposed by servers. Clients call `tools/list` for discovery, getting each
tool's name, description, JSON Schema for inputs and annotations, then `tools/call`.
Exposing retrieval over MCP means any MCP-capable assistant can search my knowledge base
without custom integration code. (`mcp_server.py`)

**Q: Which SDK? Anything surprising?**
The official Python SDK, version 2.3. In v2, FastMCP was renamed `MCPServer`; I checked
the installed package before writing code. Tool schemas come from Pydantic-annotated
signatures, so `top_k` has `minimum`/`maximum` and `query` has `maxLength` in the
advertised schema, and the SDK rejects bad arguments before my code runs.

**Q: How did you test it?**
The integration test spawns the real server over stdio with the SDK's `stdio_client`. It
initialises a `ClientSession`, lists tools and asserts the exact set of three, all
read-only. It calls search, then fetches the returned chunk and document by ID, and
checks invalid arguments and unknown tools are rejected.

**Q: Why stdio, and why is logging a concern?**
stdio suits local clients and opens no network port. stdout carries the JSON-RPC stream,
so a single stray `print` corrupts the protocol. All logging goes to stderr, and a unit
test asserts nothing is written to stdout.

## Provider abstraction, Ollama vs hosted

**Q: How are LLM providers abstracted?**
A small `LLMProvider` protocol: `generate_json(messages, schema)`, `health()`, `name`,
`model`, `is_remote`. There are three implementations: Ollama (`POST /api/chat` with
`stream: false` and the JSON schema in `format`), Grok (xAI Responses API,
`POST /v1/responses`, `store: false`) and a deterministic mock. A factory picks one from
config, and there's no fallback chain. (`llm/`)

**Q: Why no automatic fallback to the cloud?**
Silent fallback would send private documents to a third party because a local process
happened to be down. That decision belongs to the operator. A failed provider returns a
clear 503 instead.

**Q: Ollama vs hosted trade-offs?**
Ollama: private, free per call, works offline, but limited by local hardware and smaller
models tend to follow citation formats less reliably. Hosted: stronger models and no
hardware needed, but per-token cost, latency, rate limits, and documents leave the
machine. I documented exactly what's sent to xAI.

## Prompt injection

**Q: How do you handle prompt injection in documents?**
In layers:
1. The prompt declares the evidence untrusted.
2. Evidence is fenced, and delimiter sequences inside documents are escaped so they can't break out.
3. Most importantly, there's no tool or action path: model output goes into a fixed schema and extra fields like `tool_call` are logged and ignored.
4. MCP tools are read-only.

The sample corpus contains an injection, and tests check that a model that "obeys" it
changes nothing. The honest residual risk: an injection can still make the model write a
misleading sentence, which is why citations are shown.

## Filesystem safety

**Q: How do you prevent path traversal?**
Clients never send paths: the API and MCP use UUIDs and read content from the DB. Sources
come from an operator-controlled TOML file. Paths there must be relative and inside
allow-listed roots. The scanner resolves each file's real path, rejects anything that
escapes the root (symlink tricks), and doesn't traverse symlinked directories. Exceeding
a limit fails the scan instead of truncating it. (`ingestion/paths.py`)

## Incremental indexing and transactions

**Q: How does incremental indexing work?**
Each document stores a SHA-256 of its content and an `index_config_hash` (parser version,
chunk settings, embedding model). On re-index, documents whose hashes match are skipped.
Changed ones are re-parsed and re-embedded, and their chunks are replaced in a single
transaction. Files missing from a complete scan are deleted, and their chunks go with
them by cascade.

**Q: What if a scan fails halfway, or the repo can't be cloned?**
Nothing is deleted. A failed scan raises before any DB mutation, and the source is marked
`failed`. I distinguish "the directory exists and is empty", which correctly deletes
stale docs, from "the directory is missing or unreadable", which is a failure. If one
file fails to decode or embed, its previous version stays and the run is `partial`. There
are tests for each of these cases.

**Q: Why embed outside the transaction?**
Embedding is slow, CPU-bound work. Holding a DB transaction and its locks during it
would block readers for no benefit. I compute everything first, then do the short
delete-and-insert in one transaction.

**Q: Concurrent index runs?**
A PostgreSQL advisory lock keyed by source ID. A second run gets `IndexingInProgressError`
(409).

## Timeouts and failure handling

**Q: What timeouts exist?**
- httpx connect and read timeouts per provider call
- a Postgres `statement_timeout` on every connection
- a Git subprocess timeout
- an overall request timeout middleware that returns 504
- MCP blocking work runs in threads

Errors map to specific statuses: 503 for an unavailable provider or DB, 504 for a
timeout, 409 for a model mismatch, 422 for validation. Each response carries a public
message and a request ID.

**Q: Limitation of your request timeout?**
Python threads can't be killed. The client gets a 504, but the worker thread runs until
its own DB or LLM timeout fires. The inner timeouts are what actually bound resource use.

## Versioned index and safe publication

- **Q: How do you avoid serving a half-built index?** Every run writes a staging
  revision; one transaction moves `sources.published_revision_id` to it. Retrieval only
  reads documents linked to the published revision, so readers see the old or the new
  index, never a mix. Failed, cancelled or crashed runs simply never publish.
- **Q: How do citations stay valid across re-indexing?** A document row is an immutable
  version. Unchanged files are *linked* into the next revision instead of rewritten, so
  their chunk IDs don't change. The API's `document_id` is a logical ID
  (`uuid5(source, path)`), and the first version uses it as its primary key, which is
  why the migration changed no existing IDs.
- **Q: What about renames?** A file with the same content hash and config hash under a new
  path reuses the donor's chunk text and vectors: no re-embedding.

## GitHub ingestion and SSRF

- **Q: A user can submit any URL. Why is that not an SSRF hole?** Only canonical
  `https://github.com/owner/repo` URLs parse at all. The feature is off unless the operator
  sets an allowlist or a public-only flag. Before each git call, `github.com` is resolved
  and every answer must be a public address; git is then pinned to that IP with
  `http.curloptResolve`, redirects and non-https protocols are disabled, and proxies are
  refused because pinning can't be enforced through one. Everything fails closed.
- **Q: Why a bare cache and `cat-file` instead of cloning?** No working tree means no
  checkout behaviour (hooks, filters, symlinks), and one compact cache per repository makes
  refreshes incremental. Fetching exactly the resolved SHA with `--depth=1` and reading
  with network disabled means a read can never trigger a surprise download.
- **Q: Private repositories?** Operator-provided tokens only, for allowlisted repositories,
  passed via `GIT_CONFIG_*` environment variables. Never in URLs, remotes, logs, the DB or
  the browser.
- **Q: How do background jobs survive crashes?** Jobs are rows claimed with
  `FOR UPDATE SKIP LOCKED` and a lease renewed by a heartbeat. An expired lease means the
  worker died: the job is re-queued (or failed after max attempts) and its staging revision
  dropped. A partial unique index guarantees one active job per source.

## Per-request model choice

- **Q: Why not fall back to Grok when Ollama is down?** Because a fallback silently sends
  private documents to a third party. The provider is resolved *before* retrieval; an
  unavailable choice is an error with `details.provider`. The UI makes the user acknowledge
  a cloud notice before any question goes to xAI, and the response reports which provider
  answered and whether one was called at all.

## Limitations and future work

- No auth or rate limiting on the API; it's local-only by design.
- bge-small retrieval was measured once (Recall@5 0.917, MRR 0.958 on 24 answerable questions); its similarity threshold is not yet calibrated (0.55 configured, 0.783 fitted on the same data). LLM answer quality is not yet measured.
- Grounding metrics are lexical proxies. Next steps: an LLM-as-judge for faithfulness and a held-out split for threshold calibration.
- A larger, harder evaluation set; per-category breakdowns.
- An optional reranker, only if it measurably helps.
- Streaming answers; MCP streamable HTTP transport with auth.
- Per-document ACLs for multi-user deployments.

## Resume bullet (template)

> Built a local-first RAG knowledge base (FastAPI, PostgreSQL/pgvector, MCP) with
> heading-aware chunking, validated citations, and evidence-based abstention; indexed
> [N] chunks from [N] documents and measured Recall@[k] of [measured value] and MRR of
> [measured value] on a [N]-question evaluation set, backed by [N] automated tests.

**Only replace placeholders with values you have measured yourself.** At the time of
writing, the measured numbers are: 48 chunks from 8 sample documents; 333 backend and 22
UI tests passing; and, from your own bge-small run on 2026-10-10, Recall@5 0.917 / MRR
0.958 on 24 answerable questions (retrieval only). The hash-embedder reference numbers
(Recall@5 0.938 / MRR 0.906) are a pipeline check, not neural retrieval quality.
