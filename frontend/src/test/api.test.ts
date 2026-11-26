import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { api, ApiError, CLIENT_HEADER, CLIENT_ID } from "../api";
import { server, url } from "./server";

describe("api client", () => {
  it("sends the client header on mutating calls only", async () => {
    const seen: Record<string, string | null> = {};
    server.use(
      http.post(url("/api/sources/:id/refresh"), ({ request }) => {
        seen.refresh = request.headers.get(CLIENT_HEADER);
        return HttpResponse.json({ source_id: "s", job_id: "j", job_created: true });
      }),
      http.delete(url("/api/sources/:id"), ({ request }) => {
        seen.delete = request.headers.get(CLIENT_HEADER);
        return HttpResponse.json({ source_id: "s", purged: true, storage_cleanup: "done" });
      }),
      http.post(url("/api/jobs/:id/cancel"), ({ request }) => {
        seen.cancel = request.headers.get(CLIENT_HEADER);
        return HttpResponse.json({ job_id: "j", status: "cancelled" });
      }),
      http.post(url("/api/ask"), ({ request }) => {
        seen.ask = request.headers.get(CLIENT_HEADER);
        return HttpResponse.json({});
      }),
    );
    await api.refresh("s");
    await api.deleteSource("s");
    await api.cancelJob("j");
    await api.ask("q");
    expect(seen).toEqual({ refresh: CLIENT_ID, delete: CLIENT_ID, cancel: CLIENT_ID, ask: null });
  });

  it("omits llm_provider and source_id when not chosen", async () => {
    let body: unknown;
    server.use(
      http.post(url("/api/ask"), async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({});
      }),
    );
    await api.ask("what port?");
    expect(body).toEqual({ question: "what port?" });
    await api.ask("what port?", { provider: "grok", sourceId: "abc" });
    expect(body).toEqual({ question: "what port?", llm_provider: "grok", source_id: "abc" });
  });

  it("parses the error envelope including code and details", async () => {
    server.use(
      http.post(url("/api/ask"), () =>
        HttpResponse.json(
          {
            error: {
              code: "llm_provider_not_configured",
              message: "Provider 'grok' is not configured.",
              request_id: "r1",
              details: { provider: "grok" },
            },
          },
          { status: 503, headers: { "x-request-id": "r1" } },
        ),
      ),
    );
    const err = await api.ask("q", { provider: "grok" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    const apiErr = err as ApiError;
    expect(apiErr.status).toBe(503);
    expect(apiErr.code).toBe("llm_provider_not_configured");
    expect(apiErr.details).toEqual({ provider: "grok" });
    expect(apiErr.requestId).toBe("r1");
  });

  it("reports an unreachable API without throwing raw errors", async () => {
    server.use(http.get(url("/api/info"), () => HttpResponse.error()));
    await expect(api.info()).rejects.toMatchObject({ status: 0 });
  });
});
