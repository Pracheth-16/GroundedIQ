import { useState } from "react";
import { api, type GitHubInfo, type GitHubSourceResponse } from "../api";
import { errorText, shortSha } from "../format";

const URL_HINT = /^https:\/\/github\.com\/[A-Za-z0-9-]+\/[A-Za-z0-9._-]+\/?$/;

/**
 * Register a GitHub repository for indexing. The server enforces the access policy
 * (allowlist / public), URL and ref validation and network security; this form only
 * collects input. Tokens are never entered here: private repositories use operator-side
 * environment tokens.
 */
export function GitHubConnectForm({
  github,
  onRegistered,
}: {
  github: GitHubInfo | null | undefined;
  onRegistered: (result: GitHubSourceResponse) => void;
}) {
  const [url, setUrl] = useState("");
  const [ref, setRef] = useState("");
  const [subdirectory, setSubdirectory] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<GitHubSourceResponse | null>(null);

  if (!github?.enabled) {
    return (
      <div className="panel connect" aria-label="Connect GitHub repository">
        <h3>Connect a GitHub repository</h3>
        <p className="muted small">
          GitHub ingestion is disabled on this server. An operator can enable it with{" "}
          <code>ALLOWED_GITHUB_REPOSITORIES</code> (allowlist) or{" "}
          <code>ALLOW_PUBLIC_GITHUB_SOURCES=true</code>.
        </p>
      </div>
    );
  }

  const trimmed = url.trim();
  const looksValid = URL_HINT.test(trimmed);

  const submit = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const response = await api.connectGitHub(trimmed, ref.trim(), subdirectory.trim());
      setResult(response);
      onRegistered(response);
      if (response.source_created) {
        setUrl("");
        setRef("");
        setSubdirectory("");
      }
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form
      className="panel connect"
      aria-label="Connect GitHub repository"
      onSubmit={(e) => {
        e.preventDefault();
        if (looksValid && !busy) void submit();
      }}
    >
      <h3>Connect a GitHub repository</h3>
      <p className="muted small">
        {github.public_repositories_allowed
          ? "Public repositories are allowed"
          : "Only allowlisted repositories are allowed"}
        {github.allowlisted_repositories > 0
          ? ` · ${github.allowlisted_repositories} allowlisted`
          : ""}
        . Content is fetched by the server and indexed in the background.
      </p>
      <div className="connect-grid">
        <label>
          <span className="small muted">Repository URL</span>
          <input
            type="url"
            value={url}
            placeholder="https://github.com/owner/repo"
            maxLength={300}
            required
            onChange={(e) => setUrl(e.target.value)}
            aria-invalid={trimmed !== "" && !looksValid}
          />
        </label>
        <label>
          <span className="small muted">Branch, tag or commit (optional)</span>
          <input
            type="text"
            value={ref}
            placeholder="default branch"
            maxLength={255}
            onChange={(e) => setRef(e.target.value)}
          />
        </label>
        <label>
          <span className="small muted">Subdirectory (optional)</span>
          <input
            type="text"
            value={subdirectory}
            placeholder="docs"
            maxLength={512}
            onChange={(e) => setSubdirectory(e.target.value)}
          />
        </label>
      </div>
      {trimmed !== "" && !looksValid && (
        <div className="muted small">Use the form https://github.com/owner/repo.</div>
      )}
      <div className="actions">
        <button type="submit" className="primary" disabled={busy || !looksValid}>
          {busy ? "Validating…" : "Connect"}
        </button>
      </div>
      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}
      {result && (
        <div className="alert" role="status">
          {result.source_created
            ? `Connected ${result.repository} @ ${shortSha(result.resolved_commit_sha)}; indexing job ${result.job_status}.`
            : `${result.repository} is already connected; ${
                result.job_created ? "a new indexing job was queued" : "an indexing job is already active"
              }.`}
        </div>
      )}
    </form>
  );
}
