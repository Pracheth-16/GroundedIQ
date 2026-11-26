import { useState } from "react";
import { api, type AskResponse, type Info, type SearchResponse, type Source } from "../api";
import { errorText, PROVIDER_LABEL, shortSha, type Target } from "../format";
import { ChunkCard, CitationCard } from "./Cards";
import { CloudNotice } from "./CloudNotice";
import { effectiveProvider, ProviderSelector, type ProviderChoice } from "./ProviderSelector";
import { SourcePicker } from "./SourcePicker";

export function AskView({
  info,
  sources,
  onOpen,
}: {
  info: Info | null;
  sources: Source[] | null;
  onOpen: (t: Target) => void;
}) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<string>("semantic");
  const [provider, setProvider] = useState<ProviderChoice>("");
  const [sourceId, setSourceId] = useState("");
  const [cloudAck, setCloudAck] = useState(false);
  const [loading, setLoading] = useState<"ask" | "search" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [search, setSearch] = useState<SearchResponse | null>(null);

  const effective = effectiveProvider(info, provider);
  const isCloud = !!effective?.is_remote;
  const askBlocked = isCloud && !cloudAck;
  const scopedSource = sources?.find((s) => s.id === sourceId) ?? null;

  const run = async (kind: "ask" | "search") => {
    const q = question.trim();
    if (!q || (kind === "ask" && askBlocked)) return;
    setLoading(kind);
    setError(null);
    setAnswer(null);
    setSearch(null);
    const opts = {
      mode: info?.hybrid_enabled ? mode : undefined,
      sourceId: sourceId || null,
    };
    try {
      if (kind === "ask") setAnswer(await api.ask(q, { ...opts, provider: provider || null }));
      else setSearch(await api.search(q, opts));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setLoading(null);
    }
  };

  return (
    <section>
      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault();
          void run("ask");
        }}
      >
        <label htmlFor="question" className="sr-only">
          Question
        </label>
        <textarea
          id="question"
          value={question}
          maxLength={1000}
          rows={3}
          placeholder="Ask a question about the indexed documentation…"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void run("ask");
          }}
        />
        <div className="actions">
          <ProviderSelector info={info} value={provider} onChange={setProvider} disabled={!!loading} />
          <SourcePicker sources={sources} value={sourceId} onChange={setSourceId} disabled={!!loading} />
          {info?.hybrid_enabled && (
            <select value={mode} onChange={(e) => setMode(e.target.value)} aria-label="Retrieval mode">
              <option value="semantic">semantic</option>
              <option value="hybrid">hybrid (experimental)</option>
            </select>
          )}
        </div>
        {isCloud && effective && (
          <CloudNotice provider={effective} acknowledged={cloudAck} onAcknowledge={setCloudAck} />
        )}
        <div className="actions">
          <button
            type="submit"
            className="primary"
            disabled={!!loading || !question.trim() || askBlocked}
            title={askBlocked ? "Acknowledge the cloud notice to ask with this provider" : undefined}
          >
            {loading === "ask" ? "Answering…" : "Ask"}
          </button>
          <button
            type="button"
            disabled={!!loading || !question.trim()}
            onClick={() => void run("search")}
          >
            {loading === "search" ? "Searching…" : "Search only"}
          </button>
          {scopedSource && <span className="muted small">Scoped to {scopedSource.name}</span>}
        </div>
      </form>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      {answer && (
        <div className="results">
          {answer.insufficient_evidence ? (
            <div className="alert alert-abstain">
              <strong>Insufficient evidence.</strong> {answer.answer}
              <div className="muted small">
                Reason: {answer.abstention_reason ?? "unknown"} · best similarity{" "}
                {answer.top_similarity?.toFixed(3) ?? "n/a"} (threshold {answer.min_score})
              </div>
            </div>
          ) : (
            <div className="answer">
              <p>{answer.answer}</p>
            </div>
          )}
          <div className="muted small answer-meta" data-testid="answer-meta">
            {answer.llm_called === false
              ? `No model was called (${PROVIDER_LABEL[answer.provider] ?? answer.provider} selected)`
              : `Answered by ${PROVIDER_LABEL[answer.provider] ?? answer.provider}${answer.model ? ` · ${answer.model}` : ""}`}
            {" · "}
            {answer.retrieval_mode} retrieval
            {answer.index_commit_sha ? ` · commit ${shortSha(answer.index_commit_sha)}` : ""}
          </div>
          {answer.citations.length > 0 && (
            <>
              <h3>Citations</h3>
              <ul className="citations">
                {answer.citations.map((c) => (
                  <CitationCard key={c.chunk_id} c={c} onOpen={onOpen} />
                ))}
              </ul>
            </>
          )}
          {answer.grounding.rejected.length > 0 && (
            <details className="muted small">
              <summary>{answer.grounding.rejected.length} model citation(s) rejected</summary>
              <ul>
                {answer.grounding.rejected.map((r, i) => (
                  <li key={i}>
                    {r.chunk_id}: {r.reason}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}

      {search && (
        <div className="results">
          <h3>
            {search.results.length} chunk(s) · {search.mode}
          </h3>
          {search.results.length === 0 && <div className="alert">No indexed content matched.</div>}
          <ul className="chunks">
            {search.results.map((r) => (
              <ChunkCard key={r.chunk_id} r={r} onOpen={onOpen} />
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
