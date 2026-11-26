import type { ProviderInfo } from "../api";

/**
 * Shown before submission whenever the answering provider is hosted (Grok), including
 * when Grok is the server default. Asking requires acknowledging it once per page load;
 * "Search only" never calls an LLM and is unaffected.
 */
export function CloudNotice({
  provider,
  acknowledged,
  onAcknowledge,
}: {
  provider: ProviderInfo;
  acknowledged: boolean;
  onAcknowledge: (value: boolean) => void;
}) {
  return (
    <div className="alert alert-cloud" role="note" aria-label="Cloud provider notice">
      <strong>Cloud model selected.</strong> Asking with {provider.name}
      {provider.model ? ` (${provider.model})` : ""} sends your question and the retrieved
      document excerpts to xAI over the internet. Retrieval itself stays on this server, and
      &ldquo;Search only&rdquo; never contacts a model provider.
      <label className="ack">
        <input
          type="checkbox"
          checked={acknowledged}
          onChange={(e) => onAcknowledge(e.target.checked)}
        />{" "}
        I understand this question will be sent to a cloud provider.
      </label>
    </div>
  );
}
