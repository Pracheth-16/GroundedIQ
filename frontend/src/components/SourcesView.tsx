import { useEffect, useState } from "react";
import { api, type DocumentDetail, type DocumentInfo, type Info, type Source } from "../api";
import { errorText, lines, shortSha, type Target } from "../format";
import { GitHubConnectForm } from "./GitHubConnectForm";
import { SourceStatusCard } from "./SourceStatusCard";

export function SourcesView({
  info,
  sources,
  sourcesError,
  reloadSources,
  target,
  setTarget,
}: {
  info: Info | null;
  sources: Source[] | null;
  sourcesError: string | null;
  reloadSources: () => void;
  target: Target | null;
  setTarget: (t: Target | null) => void;
}) {
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [selectedSource, setSelectedSource] = useState<string | null>(target?.sourceId ?? null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const selected = sources?.find((s) => s.id === selectedSource) ?? null;
  const selectedRevision = selected?.published_revision?.id ?? selected?.last_indexed_at ?? null;

  useEffect(() => {
    if (!selectedSource) return;
    setDocuments(null);
    api.documents(selectedSource).then(setDocuments, (e) => setError(errorText(e)));
    // Reload when the published revision changes (e.g. a background job finished).
  }, [selectedSource, selectedRevision]);

  useEffect(() => {
    if (!target) {
      setDetail(null);
      return;
    }
    setSelectedSource(target.sourceId);
    api.document(target.sourceId, target.documentId).then(setDetail, (e) => setError(errorText(e)));
  }, [target]);

  useEffect(() => {
    if (detail && target?.chunkId) {
      document.getElementById(`chunk-${target.chunkId}`)?.scrollIntoView?.({ block: "center" });
    }
  }, [detail, target]);

  return (
    <section className="sources">
      <GitHubConnectForm
        github={info?.github}
        onRegistered={(r) => {
          setSelectedSource(r.source_id);
          reloadSources();
        }}
      />
      {(error || sourcesError) && (
        <div className="alert alert-error" role="alert">
          {error ?? sourcesError}
        </div>
      )}
      {notice && (
        <div className="alert" role="status">
          {notice}
        </div>
      )}
      <div className="columns">
        <div className="panel">
          <h3>Sources</h3>
          {!sources && !sourcesError && <div className="muted">Loading…</div>}
          {sources?.length === 0 && (
            <div className="muted">No sources. Connect a repository or run `groundediq index`.</div>
          )}
          <ul className="list">
            {sources?.map((s) => (
              <SourceStatusCard
                key={s.id}
                source={s}
                selected={selectedSource === s.id}
                onSelect={() => {
                  setSelectedSource(s.id);
                  setTarget(null);
                }}
                onChanged={reloadSources}
                onDeleted={(message) => {
                  setNotice(message);
                  if (selectedSource === s.id) {
                    setSelectedSource(null);
                    setDocuments(null);
                    setTarget(null);
                  }
                  reloadSources();
                }}
              />
            ))}
          </ul>
        </div>
        <div className="panel">
          <h3>Documents</h3>
          {!selectedSource && <div className="muted">Select a source.</div>}
          {selectedSource && documents?.length === 0 && (
            <div className="muted">No published documents yet.</div>
          )}
          <ul className="list">
            {documents?.map((d) => (
              <li key={d.id}>
                <button
                  className={`row ${detail?.document.id === d.id ? "active" : ""}`}
                  onClick={() => setTarget({ sourceId: d.source_id, documentId: d.id })}
                >
                  <span>{d.path}</span>
                  <span className="muted small">
                    {d.title ?? "untitled"} · {d.chunk_count} chunks
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div className="panel wide">
          <h3>{detail ? detail.document.path : "Document"}</h3>
          {!detail && <div className="muted">Select a document or open a citation.</div>}
          {detail && (
            <>
              <div className="muted small">
                {detail.document.title} · source {detail.source.name}
                {detail.document.source_revision
                  ? ` @ ${shortSha(detail.document.source_revision)}`
                  : ""}
              </div>
              {detail.truncated && (
                <div className="alert">Showing the first chunks only (size limit).</div>
              )}
              <ol className="doc-chunks">
                {detail.chunks.map((c) => (
                  <li
                    key={c.id}
                    id={`chunk-${c.id}`}
                    className={target?.chunkId === c.id ? "highlight" : undefined}
                  >
                    <div className="muted small">
                      chunk {c.chunk_index} · {lines(c)}
                      {c.heading_context ? ` · ${c.heading_context}` : ""}
                    </div>
                    <pre className="chunk-text">{c.text}</pre>
                  </li>
                ))}
              </ol>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
