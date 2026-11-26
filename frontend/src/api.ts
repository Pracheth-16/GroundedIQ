// Typed client for the GroundedIQ HTTP API. All retrieval happens on the server.
// No credentials of any kind are handled here: the UI never sees tokens or API keys.

export const API_BASE: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ??
  "http://127.0.0.1:8000";

/** Sent on mutating endpoints. CSRF hardening (forces a CORS preflight), not authentication. */
export const CLIENT_HEADER = "X-GroundedIQ-Client";
export const CLIENT_ID = "groundediq-ui";

export type ProviderName = "ollama" | "grok";

export interface ChunkResult {
  rank: number;
  chunk_id: string;
  document_id: string;
  source_id: string;
  source_name: string;
  path: string;
  title: string | null;
  heading_context: string | null;
  start_line: number;
  end_line: number;
  text: string;
  similarity: number;
  score: number;
}

export interface SearchResponse {
  query: string;
  mode: string;
  embedding_model: string;
  min_score: number;
  results: ChunkResult[];
  source_id?: string | null;
  index_commit_sha?: string | null;
}

export interface Citation {
  chunk_id: string;
  document_id: string;
  source_id: string;
  path: string;
  start_line: number;
  end_line: number;
  heading_context: string | null;
  quoted_evidence: string | null;
  quote_verified: boolean;
}

export interface AskResponse {
  answer: string;
  insufficient_evidence: boolean;
  abstention_reason: string | null;
  citations: Citation[];
  retrieval_mode: string;
  top_similarity: number | null;
  min_score: number;
  provider: string;
  model: string;
  grounding: {
    citations_proposed: number;
    citations_valid: number;
    rejected: { chunk_id: string; reason: string }[];
    ignored_fields: string[];
  };
  evidence: ChunkResult[];
  requested_provider?: string | null;
  llm_called?: boolean;
  source_id?: string | null;
  index_commit_sha?: string | null;
}

export interface ProviderInfo {
  name: string;
  model: string;
  configured: boolean;
  is_remote: boolean;
  is_default: boolean;
  selectable: boolean;
}

export interface GitHubInfo {
  enabled: boolean;
  public_repositories_allowed: boolean;
  allowlisted_repositories: number;
  client_header: string;
}

export interface Info {
  app_env: string;
  version: string;
  llm_provider: string;
  llm_model: string;
  llm_is_remote: boolean;
  embedding_provider: string;
  embedding_model: string;
  retrieval_mode: string;
  hybrid_enabled: boolean;
  default_top_k: number;
  max_top_k: number;
  min_score: number;
  default_llm_provider?: string;
  llm_providers?: ProviderInfo[];
  github?: GitHubInfo | null;
  index_worker_mode?: string;
}

export interface Revision {
  id: string;
  commit_sha: string | null;
  published_at: string | null;
  document_count: number;
  chunk_count: number;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface Job {
  id: string;
  source_id: string;
  status: JobStatus;
  phase: string | null;
  progress: Record<string, unknown>;
  attempt: number;
  max_attempts: number;
  cancel_requested: boolean;
  requested_ref: string | null;
  resolved_commit_sha: string | null;
  error_category: string | null;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export type QueryState =
  | "ready"
  | "disabled"
  | "pending"
  | "validation_failed"
  | "indexing"
  | "never_indexed";

export interface Source {
  id: string;
  name: string;
  source_type: string;
  location: string;
  git_ref: string | null;
  subdirectory?: string | null;
  enabled: boolean;
  last_indexed_at: string | null;
  last_indexed_revision: string | null;
  last_index_status: string | null;
  document_count: number;
  chunk_count: number;
  origin?: string;
  repository?: string | null;
  repo_identity?: string | null;
  access_policy?: string | null;
  validation_state?: string;
  validation_error_code?: string | null;
  query_state?: QueryState;
  published_revision?: Revision | null;
  latest_job?: Job | null;
}

export interface GitHubSourceResponse {
  source_id: string;
  job_id: string;
  source_created: boolean;
  job_created: boolean;
  repository: string;
  repo_identity: string;
  requested_ref: string | null;
  subdirectory: string | null;
  access_policy: string;
  validation_state: string;
  resolved_commit_sha: string;
  job_status: string;
}

export interface RefreshResponse {
  source_id: string;
  job_id: string;
  job_created: boolean;
}

export interface CancelResponse {
  job_id: string;
  status: string;
}

export interface PurgeResponse {
  source_id: string;
  purged: boolean;
  storage_cleanup: string;
}

export interface DocumentInfo {
  id: string;
  source_id: string;
  path: string;
  title: string | null;
  chunk_count: number;
  size_bytes: number;
  source_revision: string | null;
  last_indexed_at: string;
}

export interface ChunkInfo {
  id: string;
  chunk_index: number;
  heading_context: string | null;
  start_line: number;
  end_line: number;
  text: string;
}

export interface DocumentDetail {
  source: Source;
  document: DocumentInfo;
  chunks: ChunkInfo[];
  truncated: boolean;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly requestId: string | null,
    readonly code: string | null = null,
    readonly details: Record<string, unknown> | null = null,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit & { mutating?: boolean }): Promise<T> {
  const { mutating, ...rest } = init ?? {};
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...((rest.headers as Record<string, string> | undefined) ?? {}),
  };
  if (mutating) headers[CLIENT_HEADER] = CLIENT_ID;
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...rest, headers });
  } catch {
    throw new ApiError(`Cannot reach the API at ${API_BASE}. Is the backend running?`, 0, null);
  }
  const requestId = response.headers.get("x-request-id");
  if (!response.ok) {
    let message = `Request failed with HTTP ${response.status}`;
    let code: string | null = null;
    let details: Record<string, unknown> | null = null;
    try {
      const body = (await response.json()) as {
        error?: { message?: string; code?: string; details?: Record<string, unknown> | null };
      };
      if (body.error?.message) message = body.error.message;
      code = body.error?.code ?? null;
      details = body.error?.details ?? null;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(message, response.status, requestId, code, details);
  }
  return (await response.json()) as T;
}

export interface QueryOptions {
  topK?: number;
  mode?: string;
  sourceId?: string | null;
}

export const api = {
  info: () => request<Info>("/api/info"),
  search: (query: string, opts: QueryOptions = {}) =>
    request<SearchResponse>("/api/search", {
      method: "POST",
      body: JSON.stringify({
        query,
        top_k: opts.topK,
        mode: opts.mode,
        source_id: opts.sourceId ?? undefined,
      }),
    }),
  ask: (question: string, opts: QueryOptions & { provider?: ProviderName | null } = {}) =>
    request<AskResponse>("/api/ask", {
      method: "POST",
      body: JSON.stringify({
        question,
        top_k: opts.topK,
        mode: opts.mode,
        source_id: opts.sourceId ?? undefined,
        llm_provider: opts.provider ?? undefined,
      }),
    }),
  sources: () => request<Source[]>("/api/sources"),
  source: (sourceId: string) => request<Source>(`/api/sources/${encodeURIComponent(sourceId)}`),
  documents: (sourceId: string) =>
    request<DocumentInfo[]>(`/api/sources/${encodeURIComponent(sourceId)}/documents`),
  document: (sourceId: string, documentId: string) =>
    request<DocumentDetail>(
      `/api/sources/${encodeURIComponent(sourceId)}/documents/${encodeURIComponent(documentId)}`,
    ),
  connectGitHub: (repositoryUrl: string, ref?: string, subdirectory?: string) =>
    request<GitHubSourceResponse>("/api/sources/github", {
      method: "POST",
      mutating: true,
      body: JSON.stringify({
        repository_url: repositoryUrl,
        ref: ref || undefined,
        subdirectory: subdirectory || undefined,
      }),
    }),
  refresh: (sourceId: string) =>
    request<RefreshResponse>(`/api/sources/${encodeURIComponent(sourceId)}/refresh`, {
      method: "POST",
      mutating: true,
    }),
  deleteSource: (sourceId: string) =>
    request<PurgeResponse>(`/api/sources/${encodeURIComponent(sourceId)}`, {
      method: "DELETE",
      mutating: true,
    }),
  sourceJobs: (sourceId: string) =>
    request<Job[]>(`/api/sources/${encodeURIComponent(sourceId)}/jobs`),
  job: (jobId: string) => request<Job>(`/api/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId: string) =>
    request<CancelResponse>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      mutating: true,
    }),
};

export function isActiveJob(job: Job | null | undefined): boolean {
  return !!job && (job.status === "queued" || job.status === "running");
}
