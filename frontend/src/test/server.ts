// In-memory fake of the GroundedIQ API for component tests (MSW, node interceptors).
import { http, HttpResponse } from "msw";
import { setupServer } from "msw/node";
import {
  API_BASE,
  CLIENT_HEADER,
  type AskResponse,
  type Info,
  type Job,
  type Source,
} from "../api";

export const url = (path: string) => `${API_BASE}${path}`;

export function makeInfo(overrides: Partial<Info> = {}): Info {
  return {
    app_env: "test",
    version: "0.2.0",
    llm_provider: "ollama",
    llm_model: "llama3.1:8b",
    llm_is_remote: false,
    embedding_provider: "fastembed",
    embedding_model: "BAAI/bge-small-en-v1.5",
    retrieval_mode: "semantic",
    hybrid_enabled: false,
    default_top_k: 5,
    max_top_k: 20,
    min_score: 0.55,
    default_llm_provider: "ollama",
    llm_providers: [
      { name: "ollama", model: "llama3.1:8b", configured: true, is_remote: false, is_default: true, selectable: true },
      { name: "grok", model: "grok-4", configured: true, is_remote: true, is_default: false, selectable: true },
    ],
    github: { enabled: true, public_repositories_allowed: true, allowlisted_repositories: 0, client_header: CLIENT_HEADER },
    index_worker_mode: "inprocess",
    ...overrides,
  };
}

export function makeJob(overrides: Partial<Job> = {}): Job {
  return {
    id: "job-1",
    source_id: "src-gh",
    status: "running",
    phase: "embedding",
    progress: { files_total: 10, files_done: 4 },
    attempt: 1,
    max_attempts: 3,
    cancel_requested: false,
    requested_ref: null,
    resolved_commit_sha: "a".repeat(40),
    error_category: null,
    error_code: null,
    error_message: null,
    created_at: "2026-10-14T10:00:00Z",
    started_at: "2026-10-14T10:00:01Z",
    finished_at: null,
    ...overrides,
  };
}

export function makeSource(overrides: Partial<Source> = {}): Source {
  return {
    id: "src-docs",
    name: "docs",
    source_type: "local",
    location: "./data/sources/docs",
    git_ref: null,
    subdirectory: null,
    enabled: true,
    last_indexed_at: "2026-10-14T09:00:00Z",
    last_indexed_revision: null,
    last_index_status: "succeeded",
    document_count: 3,
    chunk_count: 12,
    origin: "config",
    repository: null,
    repo_identity: null,
    access_policy: null,
    validation_state: "valid",
    validation_error_code: null,
    query_state: "ready",
    published_revision: {
      id: "rev-1",
      commit_sha: null,
      published_at: "2026-10-14T09:00:00Z",
      document_count: 3,
      chunk_count: 12,
    },
    latest_job: null,
    ...overrides,
  };
}

export function makeGitHubSource(overrides: Partial<Source> = {}): Source {
  return makeSource({
    id: "src-gh",
    name: "octo-handbook",
    source_type: "github",
    location: "github.com/octo/handbook",
    origin: "api",
    repository: "https://github.com/octo/handbook",
    repo_identity: "github.com/octo/handbook",
    access_policy: "public",
    published_revision: {
      id: "rev-gh",
      commit_sha: "b".repeat(40),
      published_at: "2026-10-14T09:30:00Z",
      document_count: 5,
      chunk_count: 20,
    },
    ...overrides,
  });
}

export function makeAnswer(overrides: Partial<AskResponse> = {}): AskResponse {
  return {
    answer: "The coordinator listens on port 7400 [1].",
    insufficient_evidence: false,
    abstention_reason: null,
    citations: [
      {
        chunk_id: "c1",
        document_id: "d1",
        source_id: "src-docs",
        path: "ops/ports.md",
        start_line: 3,
        end_line: 5,
        heading_context: "Ports",
        quoted_evidence: "listens on port 7400",
        quote_verified: true,
      },
    ],
    retrieval_mode: "semantic",
    top_similarity: 0.81,
    min_score: 0.55,
    provider: "ollama",
    model: "llama3.1:8b",
    grounding: { citations_proposed: 1, citations_valid: 1, rejected: [], ignored_fields: [] },
    evidence: [],
    requested_provider: null,
    llm_called: true,
    source_id: null,
    index_commit_sha: null,
    ...overrides,
  };
}

/** Mutable state the default handlers serve; tests adjust it before rendering. */
export const state: {
  info: Info;
  sources: Source[];
  askBodies: Record<string, unknown>[];
  searchBodies: Record<string, unknown>[];
  mutatingHeaders: (string | null)[];
  sourcesCalls: number;
} = {
  info: makeInfo(),
  sources: [makeSource()],
  askBodies: [],
  searchBodies: [],
  mutatingHeaders: [],
  sourcesCalls: 0,
};

export function resetState(): void {
  state.info = makeInfo();
  state.sources = [makeSource()];
  state.askBodies = [];
  state.searchBodies = [];
  state.mutatingHeaders = [];
  state.sourcesCalls = 0;
}

export const handlers = [
  http.get(url("/api/info"), () => HttpResponse.json(state.info)),
  http.get(url("/api/sources"), () => {
    state.sourcesCalls += 1;
    return HttpResponse.json(state.sources);
  }),
  http.get(url("/api/sources/:id/documents"), () => HttpResponse.json([])),
  http.post(url("/api/ask"), async ({ request }) => {
    const body = (await request.json()) as Record<string, unknown>;
    state.askBodies.push(body);
    const provider = (body.llm_provider as string | undefined) ?? state.info.default_llm_provider;
    return HttpResponse.json(
      makeAnswer({ provider, requested_provider: (body.llm_provider as string | undefined) ?? null }),
    );
  }),
  http.post(url("/api/search"), async ({ request }) => {
    const body = (await request.json()) as Record<string, unknown>;
    state.searchBodies.push(body);
    return HttpResponse.json({
      query: body.query,
      mode: "semantic",
      embedding_model: "BAAI/bge-small-en-v1.5",
      min_score: 0.55,
      results: [],
      source_id: body.source_id ?? null,
    });
  }),
];

export const server = setupServer(...handlers);
