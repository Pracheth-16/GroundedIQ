import { useState } from "react";
import { api, isActiveJob, type Job, type Source } from "../api";
import { errorText, QUERY_STATE_LABEL, shortSha } from "../format";

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function JobProgress({ job }: { job: Job }) {
  const total = num(job.progress.files_total);
  const done = num(job.progress.files_done);
  const pct = total && done !== null ? Math.min(100, Math.round((done / total) * 100)) : null;
  const active = isActiveJob(job);
  return (
    <div className="job" data-testid="job-progress">
      <div className="small">
        <span className={`pill pill-${job.status}`}>{job.status}</span>{" "}
        {active && job.phase ? <span className="muted">{job.phase}</span> : null}
        {job.cancel_requested && active ? <span className="muted"> · cancelling…</span> : null}
        {job.attempt > 1 ? (
          <span className="muted">
            {" "}
            · attempt {job.attempt}/{job.max_attempts}
          </span>
        ) : null}
      </div>
      {active && pct !== null && (
        <progress max={100} value={pct} aria-label="Indexing progress">
          {pct}%
        </progress>
      )}
      {job.status === "queued" && job.phase === "retry_wait" && job.error_message && (
        <div className="small muted">Retrying after a temporary failure: {job.error_message}</div>
      )}
      {job.status === "succeeded" && job.error_code === "partial" && job.error_message && (
        <div className="small warn-text">{job.error_message} Their previous versions are kept.</div>
      )}
      {job.status === "failed" && job.error_message && (
        <div className="small error-text">
          {job.error_message}
          {job.error_code ? <span className="muted"> ({job.error_code})</span> : null}
        </div>
      )}
    </div>
  );
}

/**
 * Status and actions for one source. Refresh / delete apply only to sources registered
 * through the API; config sources are managed in sources.toml and the CLI.
 */
export function SourceStatusCard({
  source,
  selected,
  onSelect,
  onChanged,
  onDeleted,
}: {
  source: Source;
  selected: boolean;
  onSelect: () => void;
  onChanged: () => void;
  onDeleted: (message: string) => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState<"refresh" | "cancel" | "delete" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const state = source.query_state ?? (source.enabled ? "ready" : "disabled");
  const job = source.latest_job ?? null;
  const active = isActiveJob(job);
  const managed = source.origin === "api";
  const revision = source.published_revision ?? null;

  const act = async (kind: "refresh" | "cancel" | "delete") => {
    setBusy(kind);
    setError(null);
    try {
      if (kind === "refresh") await api.refresh(source.id);
      if (kind === "cancel" && job) await api.cancelJob(job.id);
      if (kind === "delete") {
        const result = await api.deleteSource(source.id);
        onDeleted(
          `Deleted ${source.name}.` +
            (result.storage_cleanup === "pending" ? " Local cache cleanup is pending." : ""),
        );
        return;
      }
      onChanged();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(null);
      setConfirming(false);
    }
  };

  return (
    <li className={`source-card ${selected ? "active" : ""}`} aria-label={`Source ${source.name}`}>
      <button className="row" onClick={onSelect}>
        <strong>{source.name}</strong>
        <span className="muted small">
          {source.repository ?? source.source_type}
          {source.git_ref ? ` @ ${source.git_ref}` : ""}
          {source.subdirectory ? ` /${source.subdirectory}` : ""}
        </span>
        <span className="muted small">
          {source.document_count} docs · {source.chunk_count} chunks
          {revision?.commit_sha ? ` · commit ${shortSha(revision.commit_sha)}` : ""}
        </span>
      </button>
      <div className="source-meta small">
        <span className={`pill state-${state}`}>{QUERY_STATE_LABEL[state]}</span>
        {managed && <span className="pill">GitHub · {source.access_policy ?? "?"}</span>}
        {source.validation_error_code && (
          <span className="muted"> {source.validation_error_code}</span>
        )}
        {revision?.published_at && (
          <span className="muted"> published {new Date(revision.published_at).toLocaleString()}</span>
        )}
      </div>
      {job && <JobProgress job={job} />}
      {state === "ready" && job?.status === "failed" && (
        <div className="small muted">The last successful index is still being served.</div>
      )}
      {managed && (
        <div className="actions">
          <button disabled={!!busy || active} onClick={() => void act("refresh")}>
            {busy === "refresh" ? "Queuing…" : "Refresh"}
          </button>
          {active && job && (
            <button disabled={!!busy || job.cancel_requested} onClick={() => void act("cancel")}>
              {busy === "cancel" ? "Cancelling…" : "Cancel job"}
            </button>
          )}
          {!confirming ? (
            <button
              className="danger"
              disabled={!!busy || job?.status === "running"}
              title={job?.status === "running" ? "Cancel the running job before deleting" : undefined}
              onClick={() => setConfirming(true)}
            >
              Delete
            </button>
          ) : (
            <span className="confirm" role="group" aria-label="Confirm delete">
              <span className="small">Delete {source.name} and its index?</span>
              <button className="danger" disabled={!!busy} onClick={() => void act("delete")}>
                {busy === "delete" ? "Deleting…" : "Confirm delete"}
              </button>
              <button disabled={!!busy} onClick={() => setConfirming(false)}>
                Keep
              </button>
            </span>
          )}
        </div>
      )}
      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}
    </li>
  );
}
