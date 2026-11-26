import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import App, { POLL_INTERVAL_MS } from "../App";
import { CLIENT_HEADER, CLIENT_ID } from "../api";
import { makeGitHubSource, makeInfo, makeJob, makeSource, server, state, url } from "./server";

async function openSources() {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByText(/Default: Ollama/);
  await user.click(screen.getByRole("tab", { name: "Sources" }));
  return user;
}

describe("GitHub connection", () => {
  it("explains how to enable ingestion when the server has it disabled", async () => {
    state.info = makeInfo({
      github: { enabled: false, public_repositories_allowed: false, allowlisted_repositories: 0, client_header: CLIENT_HEADER },
    });
    await openSources();
    const form = await screen.findByLabelText("Connect GitHub repository");
    expect(form).toHaveTextContent("GitHub ingestion is disabled on this server");
    expect(within(form).queryByRole("button", { name: "Connect" })).toBeNull();
  });

  it("validates the URL shape and registers with the client header", async () => {
    let seen: { header: string | null; body: unknown } | null = null;
    server.use(
      http.post(url("/api/sources/github"), async ({ request }) => {
        seen = { header: request.headers.get(CLIENT_HEADER), body: await request.json() };
        state.sources = [makeSource(), makeGitHubSource({ latest_job: makeJob({ status: "queued", phase: null, progress: {} }) })];
        return HttpResponse.json(
          {
            source_id: "src-gh",
            job_id: "job-1",
            source_created: true,
            job_created: true,
            repository: "https://github.com/octo/handbook",
            repo_identity: "github.com/octo/handbook",
            requested_ref: "main",
            subdirectory: "docs",
            access_policy: "public",
            validation_state: "valid",
            resolved_commit_sha: "c".repeat(40),
            job_status: "queued",
          },
          { status: 202 },
        );
      }),
    );
    const user = await openSources();
    const form = await screen.findByLabelText("Connect GitHub repository");
    const connect = within(form).getByRole("button", { name: "Connect" });

    await user.type(within(form).getByLabelText("Repository URL"), "http://example.com/x");
    expect(connect).toBeDisabled();
    expect(form).toHaveTextContent("Use the form https://github.com/owner/repo.");

    await user.clear(within(form).getByLabelText("Repository URL"));
    await user.type(within(form).getByLabelText("Repository URL"), "https://github.com/octo/handbook");
    await user.type(within(form).getByLabelText(/Branch, tag or commit/), "main");
    await user.type(within(form).getByLabelText(/Subdirectory/), "docs");
    await user.click(connect);

    expect(await within(form).findByRole("status")).toHaveTextContent(
      "Connected https://github.com/octo/handbook @ cccccccccc; indexing job queued.",
    );
    expect(seen).toEqual({
      header: CLIENT_ID,
      body: { repository_url: "https://github.com/octo/handbook", ref: "main", subdirectory: "docs" },
    });
    expect(await screen.findByLabelText("Source octo-handbook")).toBeInTheDocument();
  });

  it("shows policy rejections from the server", async () => {
    server.use(
      http.post(url("/api/sources/github"), () =>
        HttpResponse.json(
          { error: { code: "github_repository_not_allowed", message: "This repository is not allowed by the server's GitHub policy.", request_id: "r2" } },
          { status: 403, headers: { "x-request-id": "r2" } },
        ),
      ),
    );
    const user = await openSources();
    const form = await screen.findByLabelText("Connect GitHub repository");
    await user.type(within(form).getByLabelText("Repository URL"), "https://github.com/evil/repo");
    await user.click(within(form).getByRole("button", { name: "Connect" }));
    expect(await within(form).findByRole("alert")).toHaveTextContent(
      "This repository is not allowed by the server's GitHub policy. (request r2)",
    );
  });
});

describe("source status and job actions", () => {
  it("shows progress for a running job and polls until it finishes", async () => {
    state.sources = [makeGitHubSource({ latest_job: makeJob() })];
    await openSources();
    const card = await screen.findByLabelText("Source octo-handbook");
    expect(within(card).getByTestId("job-progress")).toHaveTextContent("running");
    expect(within(card).getByRole("button", { name: "Delete" })).toBeDisabled();
    expect(within(card).getByRole("progressbar", { name: "Indexing progress" })).toHaveAttribute("value", "40");

    const callsBefore = state.sourcesCalls;
    state.sources = [makeGitHubSource({ latest_job: makeJob({ status: "succeeded", phase: "done", finished_at: "2026-10-14T10:01:00Z" }) })];
    await waitFor(() => expect(within(screen.getByLabelText("Source octo-handbook")).getByTestId("job-progress")).toHaveTextContent("succeeded"), {
      timeout: POLL_INTERVAL_MS * 3,
    });
    expect(state.sourcesCalls).toBeGreaterThan(callsBefore);

    // No more polling once nothing is active.
    const settled = state.sourcesCalls;
    await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS + 500));
    expect(state.sourcesCalls).toBe(settled);
  }, 15_000);

  it("keeps serving the last good index when a refresh fails", async () => {
    state.sources = [
      makeGitHubSource({
        latest_job: makeJob({
          status: "failed",
          error_code: "repository_not_found_or_private",
          error_message: "The repository was not found or is private.",
          finished_at: "2026-10-14T10:01:00Z",
        }),
      }),
    ];
    await openSources();
    const card = await screen.findByLabelText("Source octo-handbook");
    expect(card).toHaveTextContent("The repository was not found or is private. (repository_not_found_or_private)");
    expect(card).toHaveTextContent("The last successful index is still being served.");
    expect(card).toHaveTextContent("ready");
  });

  it("refreshes and cancels with the client header", async () => {
    const headers: (string | null)[] = [];
    state.sources = [makeGitHubSource()];
    server.use(
      http.post(url("/api/sources/:id/refresh"), ({ request }) => {
        headers.push(request.headers.get(CLIENT_HEADER));
        state.sources = [makeGitHubSource({ latest_job: makeJob({ status: "queued", phase: null, progress: {} }) })];
        return HttpResponse.json({ source_id: "src-gh", job_id: "job-1", job_created: true }, { status: 202 });
      }),
      http.post(url("/api/jobs/:id/cancel"), ({ request, params }) => {
        headers.push(request.headers.get(CLIENT_HEADER));
        expect(params.id).toBe("job-1");
        state.sources = [makeGitHubSource({ latest_job: makeJob({ status: "cancelled", finished_at: "2026-10-14T10:02:00Z" }) })];
        return HttpResponse.json({ job_id: "job-1", status: "cancelled" });
      }),
    );
    const user = await openSources();
    let card = await screen.findByLabelText("Source octo-handbook");
    await user.click(within(card).getByRole("button", { name: "Refresh" }));

    card = screen.getByLabelText("Source octo-handbook");
    const cancel = await within(card).findByRole("button", { name: "Cancel job" });
    expect(within(card).getByRole("button", { name: "Refresh" })).toBeDisabled();
    expect(within(card).getByRole("button", { name: "Delete" })).toBeEnabled(); // queued, not running
    await user.click(cancel);
    await waitFor(() =>
      expect(within(screen.getByLabelText("Source octo-handbook")).getByTestId("job-progress")).toHaveTextContent("cancelled"),
    );
    expect(headers).toEqual([CLIENT_ID, CLIENT_ID]);
  });

  it("asks for confirmation before deleting and can be kept", async () => {
    let deleted = 0;
    state.sources = [makeSource(), makeGitHubSource()];
    server.use(
      http.delete(url("/api/sources/:id"), ({ params }) => {
        deleted += 1;
        expect(params.id).toBe("src-gh");
        state.sources = [makeSource()];
        return HttpResponse.json({ source_id: "src-gh", purged: true, storage_cleanup: "pending" });
      }),
    );
    const user = await openSources();
    const card = await screen.findByLabelText("Source octo-handbook");
    await user.click(within(card).getByRole("button", { name: "Delete" }));
    await user.click(within(card).getByRole("button", { name: "Keep" }));
    expect(deleted).toBe(0);

    await user.click(within(card).getByRole("button", { name: "Delete" }));
    await user.click(within(card).getByRole("button", { name: "Confirm delete" }));
    expect(await screen.findByRole("status")).toHaveTextContent(
      "Deleted octo-handbook. Local cache cleanup is pending.",
    );
    await waitFor(() => expect(screen.queryByLabelText("Source octo-handbook")).toBeNull());
    expect(deleted).toBe(1);
  });

  it("explains retries and partial results", async () => {
    state.sources = [
      makeGitHubSource({
        id: "a",
        name: "retrying",
        latest_job: makeJob({
          status: "queued",
          phase: "retry_wait",
          attempt: 1,
          error_category: "transient",
          error_code: "embedding_error",
          error_message: "1 file(s) failed temporarily; retrying.",
        }),
      }),
      makeGitHubSource({
        id: "b",
        name: "partial",
        latest_job: makeJob({
          status: "succeeded",
          phase: "done",
          error_code: "partial",
          error_message: "2 file(s) were not indexed.",
          finished_at: "2026-10-14T10:01:00Z",
        }),
      }),
    ];
    await openSources();
    expect(await screen.findByLabelText("Source retrying")).toHaveTextContent(
      "Retrying after a temporary failure: 1 file(s) failed temporarily; retrying.",
    );
    expect(screen.getByLabelText("Source partial")).toHaveTextContent(
      "2 file(s) were not indexed. Their previous versions are kept.",
    );
  });

  it("offers no refresh/delete for sources managed by sources.toml", async () => {
    await openSources();
    const card = await screen.findByLabelText("Source docs");
    expect(within(card).queryByRole("button", { name: "Refresh" })).toBeNull();
    expect(within(card).queryByRole("button", { name: "Delete" })).toBeNull();
  });
});
