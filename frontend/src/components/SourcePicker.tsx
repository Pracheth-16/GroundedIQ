import type { Source } from "../api";
import { QUERY_STATE_LABEL } from "../format";

/** Restrict search/ask to one source. "" means all ready sources. */
export function SourcePicker({
  sources,
  value,
  onChange,
  disabled,
}: {
  sources: Source[] | null;
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
}) {
  return (
    <label className="field-inline">
      <span className="small muted">Source</span>
      <select
        aria-label="Source scope"
        value={value}
        disabled={disabled || !sources}
        onChange={(e) => onChange(e.target.value)}
      >
        <option value="">All sources</option>
        {sources?.map((s) => {
          const state = s.query_state ?? (s.enabled ? "ready" : "disabled");
          return (
            <option key={s.id} value={s.id} disabled={state !== "ready"}>
              {s.name}
              {state !== "ready" ? ` — ${QUERY_STATE_LABEL[state]}` : ""}
            </option>
          );
        })}
      </select>
    </label>
  );
}
