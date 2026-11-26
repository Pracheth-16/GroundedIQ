import type { ChunkResult, Citation } from "../api";
import { lines, type Target } from "../format";

// All document text is rendered as plain text (React escapes it). Untrusted Markdown is
// never converted to HTML, so indexed content cannot inject scripts into the page.

export function CitationCard({ c, onOpen }: { c: Citation; onOpen: (t: Target) => void }) {
  return (
    <li className="citation">
      <button
        className="link"
        onClick={() =>
          onOpen({ sourceId: c.source_id, documentId: c.document_id, chunkId: c.chunk_id })
        }
      >
        {c.path} <span className="muted">{lines(c)}</span>
      </button>
      {c.heading_context && <div className="muted small">{c.heading_context}</div>}
      {c.quoted_evidence ? (
        <blockquote>{c.quoted_evidence}</blockquote>
      ) : (
        <div className="muted small">Quote could not be verified against the chunk; not shown.</div>
      )}
      <span className={`pill ${c.quote_verified ? "pill-ok" : "pill-warn"}`}>
        {c.quote_verified ? "quote verified" : "unverified"}
      </span>
    </li>
  );
}

export function ChunkCard({ r, onOpen }: { r: ChunkResult; onOpen: (t: Target) => void }) {
  return (
    <li className="chunk">
      <div className="chunk-head">
        <span className="rank">#{r.rank}</span>
        <button
          className="link"
          onClick={() =>
            onOpen({ sourceId: r.source_id, documentId: r.document_id, chunkId: r.chunk_id })
          }
        >
          {r.source_name}/{r.path} <span className="muted">{lines(r)}</span>
        </button>
        <span className="score" title="Cosine similarity (1 − cosine distance)">
          sim {r.similarity.toFixed(3)}
        </span>
      </div>
      {r.heading_context && <div className="muted small">{r.heading_context}</div>}
      <pre className="chunk-text">{r.text}</pre>
    </li>
  );
}
