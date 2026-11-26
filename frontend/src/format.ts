import { ApiError, type QueryState } from "./api";

export type Target = { sourceId: string; documentId: string; chunkId?: string };

export function errorText(err: unknown): string {
  if (err instanceof ApiError) {
    return err.requestId ? `${err.message} (request ${err.requestId})` : err.message;
  }
  return "Unexpected error.";
}

export function lines(c: { start_line: number; end_line: number }): string {
  return c.start_line === c.end_line ? `L${c.start_line}` : `L${c.start_line}–${c.end_line}`;
}

export function shortSha(sha: string | null | undefined): string {
  return sha ? sha.slice(0, 10) : "";
}

export const QUERY_STATE_LABEL: Record<QueryState, string> = {
  ready: "ready",
  disabled: "disabled",
  pending: "pending validation",
  validation_failed: "validation failed",
  indexing: "indexing (first run)",
  never_indexed: "not indexed yet",
};

export const PROVIDER_LABEL: Record<string, string> = {
  ollama: "Ollama (local)",
  grok: "Grok (xAI cloud)",
  mock: "Mock (test only)",
};
