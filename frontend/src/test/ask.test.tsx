import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import App from "../App";
import { makeAnswer, makeGitHubSource, makeInfo, makeSource, server, state, url } from "./server";

async function renderReady() {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByText(/Default: Ollama/);
  await waitFor(() => expect(screen.getByLabelText("Source scope")).not.toBeDisabled());
  return user;
}

describe("asking with provider selection", () => {
  it("uses the server default without a cloud notice and omits llm_provider", async () => {
    const user = await renderReady();
    expect(screen.queryByRole("note", { name: /cloud provider notice/i })).toBeNull();
    await user.type(screen.getByLabelText("Question"), "What port?");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByTestId("answer-meta")).toHaveTextContent("Answered by Ollama (local)");
    expect(state.askBodies).toEqual([{ question: "What port?" }]);
  });

  it("requires acknowledging the cloud notice before asking with Grok", async () => {
    const user = await renderReady();
    await user.type(screen.getByLabelText("Question"), "What port?");
    await user.selectOptions(screen.getByLabelText("LLM provider"), "grok");

    const notice = screen.getByRole("note", { name: /cloud provider notice/i });
    expect(notice).toHaveTextContent(/sends your question and the retrieved document excerpts to xAI/);
    const ask = screen.getByRole("button", { name: "Ask" });
    expect(ask).toBeDisabled();
    await user.click(ask);
    expect(state.askBodies).toHaveLength(0);

    await user.click(within(notice).getByRole("checkbox"));
    expect(ask).toBeEnabled();
    await user.click(ask);
    expect(await screen.findByTestId("answer-meta")).toHaveTextContent("Answered by Grok (xAI cloud)");
    expect(state.askBodies).toEqual([{ question: "What port?", llm_provider: "grok" }]);
  });

  it("shows the cloud notice when Grok is the server default", async () => {
    state.info = makeInfo({
      default_llm_provider: "grok",
      llm_provider: "grok",
      llm_model: "grok-4",
      llm_is_remote: true,
      llm_providers: [
        { name: "ollama", model: "llama3.1:8b", configured: true, is_remote: false, is_default: false, selectable: true },
        { name: "grok", model: "grok-4", configured: true, is_remote: true, is_default: true, selectable: true },
      ],
    });
    const user = userEvent.setup();
    render(<App />);
    await screen.findByText(/Default: Grok/);
    expect(screen.getByRole("note", { name: /cloud provider notice/i })).toBeInTheDocument();
    await user.type(screen.getByLabelText("Question"), "q");
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled();

    // Picking the local provider removes the notice and the block.
    await user.selectOptions(screen.getByLabelText("LLM provider"), "ollama");
    expect(screen.queryByRole("note", { name: /cloud provider notice/i })).toBeNull();
    expect(screen.getByRole("button", { name: "Ask" })).toBeEnabled();
  });

  it("disables providers the server reports as not configured", async () => {
    state.info = makeInfo({
      llm_providers: [
        { name: "ollama", model: "llama3.1:8b", configured: true, is_remote: false, is_default: true, selectable: true },
        { name: "grok", model: "grok-4", configured: false, is_remote: true, is_default: false, selectable: true },
      ],
    });
    await renderReady();
    const option = screen.getByRole("option", { name: /Grok .*not configured/ });
    expect(option).toBeDisabled();
    expect(screen.queryByRole("option", { name: /mock/i })).toBeNull();
  });

  it("search only never needs the cloud acknowledgement and never sends a provider", async () => {
    const user = await renderReady();
    await user.selectOptions(screen.getByLabelText("LLM provider"), "grok");
    await user.type(screen.getByLabelText("Question"), "ports");
    await user.click(screen.getByRole("button", { name: "Search only" }));
    expect(await screen.findByText(/0 chunk\(s\)/)).toBeInTheDocument();
    expect(state.searchBodies).toEqual([{ query: "ports" }]);
    expect(state.askBodies).toHaveLength(0);
  });

  it("scopes ask to the chosen source and disables sources that are not ready", async () => {
    state.sources = [
      makeSource(),
      makeGitHubSource({ query_state: "never_indexed", published_revision: null }),
    ];
    const user = await renderReady();
    expect(screen.getByRole("option", { name: /octo-handbook — not indexed yet/ })).toBeDisabled();
    await user.selectOptions(screen.getByLabelText("Source scope"), "src-docs");
    await user.type(screen.getByLabelText("Question"), "What port?");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    await screen.findByTestId("answer-meta");
    expect(state.askBodies).toEqual([{ question: "What port?", source_id: "src-docs" }]);
  });

  it("shows provider errors instead of silently falling back", async () => {
    server.use(
      http.post(url("/api/ask"), () =>
        HttpResponse.json(
          {
            error: {
              code: "llm_provider_unavailable",
              message: "The ollama provider is unavailable.",
              request_id: "req-9",
              details: { provider: "ollama" },
            },
          },
          { status: 503, headers: { "x-request-id": "req-9" } },
        ),
      ),
    );
    const user = await renderReady();
    await user.type(screen.getByLabelText("Question"), "What port?");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The ollama provider is unavailable. (request req-9)",
    );
    expect(screen.queryByTestId("answer-meta")).toBeNull();
  });

  it("states when no model was called for an abstention", async () => {
    server.use(
      http.post(url("/api/ask"), () =>
        HttpResponse.json(
          makeAnswer({
            answer: "I don't have enough evidence to answer.",
            insufficient_evidence: true,
            abstention_reason: "below_threshold",
            citations: [],
            top_similarity: 0.31,
            llm_called: false,
            provider: "grok",
          }),
        ),
      ),
    );
    const user = await renderReady();
    await user.type(screen.getByLabelText("Question"), "unrelated");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Insufficient evidence.")).toBeInTheDocument();
    expect(screen.getByTestId("answer-meta")).toHaveTextContent(
      "No model was called (Grok (xAI cloud) selected)",
    );
  });

  it("renders retrieved text as plain text, never HTML", async () => {
    server.use(
      http.post(url("/api/ask"), () =>
        HttpResponse.json(makeAnswer({ answer: '<img src=x onerror="alert(1)"> port 7400' })),
      ),
    );
    const user = await renderReady();
    await user.type(screen.getByLabelText("Question"), "q");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText(/<img src=x onerror="alert\(1\)"> port 7400/)).toBeInTheDocument();
    expect(document.querySelector("img")).toBeNull();
  });
});
