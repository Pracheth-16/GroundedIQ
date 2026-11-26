import { useCallback, useEffect, useRef, useState } from "react";
import { api, isActiveJob, type Info, type Source } from "./api";
import { AskView } from "./components/AskView";
import { SourcesView } from "./components/SourcesView";
import { errorText, PROVIDER_LABEL, type Target } from "./format";

type Tab = "ask" | "sources";

/** How often source/job status is refreshed while any indexing job is active. */
export const POLL_INTERVAL_MS = 2000;

function ProviderBadge({ info, error }: { info: Info | null; error: string | null }) {
  if (error) return <span className="badge badge-error">API unavailable</span>;
  if (!info) return <span className="badge">connecting…</span>;
  const name = info.default_llm_provider ?? info.llm_provider;
  const label = `${PROVIDER_LABEL[name] ?? name}${info.llm_model ? ` · ${info.llm_model}` : ""}`;
  return (
    <div className="badges">
      <span
        className={`badge ${info.llm_is_remote ? "badge-remote" : "badge-local"}`}
        title={
          info.llm_is_remote
            ? "Hosted provider: questions and retrieved evidence are sent to the provider."
            : "Local provider: prompts stay on this machine."
        }
      >
        Default: {label}
      </span>
      <span className="badge" title="Embedding model used for retrieval">
        {info.embedding_model}
      </span>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [info, setInfo] = useState<Info | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [sources, setSources] = useState<Source[] | null>(null);
  const [sourcesError, setSourcesError] = useState<string | null>(null);
  const [target, setTarget] = useState<Target | null>(null);
  const latestRequest = useRef(0);

  // Every call fetches; only the newest response is applied, so a slow poll can never
  // overwrite the state produced by a later refresh/cancel/delete.
  const reloadSources = useCallback(() => {
    const id = ++latestRequest.current;
    api.sources().then(
      (list) => {
        if (id !== latestRequest.current) return;
        setSources(list);
        setSourcesError(null);
      },
      (e) => {
        if (id === latestRequest.current) setSourcesError(errorText(e));
      },
    );
  }, []);

  useEffect(() => {
    api.info().then(setInfo, (e) => setInfoError(errorText(e)));
    reloadSources();
  }, [reloadSources]);

  // Poll only while some job is queued/running; stop as soon as all are finished.
  const anyActive = !!sources?.some((s) => isActiveJob(s.latest_job));
  useEffect(() => {
    if (!anyActive) return;
    const timer = setInterval(reloadSources, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [anyActive, reloadSources]);

  const open = useCallback((t: Target) => {
    setTarget(t);
    setTab("sources");
  }, []);

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="logo" aria-hidden>
            ◆
          </span>
          <div>
            <h1>GroundedIQ</h1>
            <div className="muted small">Answers grounded in your documentation, with citations.</div>
          </div>
        </div>
        <ProviderBadge info={info} error={infoError} />
      </header>
      {infoError && <div className="alert alert-error">{infoError}</div>}
      <nav className="tabs" role="tablist">
        <button
          role="tab"
          aria-selected={tab === "ask"}
          className={tab === "ask" ? "active" : ""}
          onClick={() => setTab("ask")}
        >
          Ask
        </button>
        <button
          role="tab"
          aria-selected={tab === "sources"}
          className={tab === "sources" ? "active" : ""}
          onClick={() => {
            setTab("sources");
            reloadSources();
          }}
        >
          Sources
        </button>
      </nav>
      <main>
        <div hidden={tab !== "ask"}>
          <AskView info={info} sources={sources} onOpen={open} />
        </div>
        {tab === "sources" && (
          <SourcesView
            info={info}
            sources={sources}
            sourcesError={sourcesError}
            reloadSources={reloadSources}
            target={target}
            setTarget={setTarget}
          />
        )}
      </main>
      <footer className="muted small">
        Retrieved text is untrusted data and is shown as plain text. Answers can still be wrong;
        check the citations.
      </footer>
    </div>
  );
}
