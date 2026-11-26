import type { Info, ProviderInfo, ProviderName } from "../api";
import { PROVIDER_LABEL } from "../format";

/** "" means "use the server default" (the request omits llm_provider). */
export type ProviderChoice = "" | ProviderName;

export function selectableProviders(info: Info | null): ProviderInfo[] {
  return (info?.llm_providers ?? []).filter((p) => p.selectable);
}

/** The provider that will actually answer, given the current choice. */
export function effectiveProvider(info: Info | null, choice: ProviderChoice): ProviderInfo | null {
  if (!info) return null;
  const providers = info.llm_providers ?? [];
  const name = choice || info.default_llm_provider || info.llm_provider;
  return (
    providers.find((p) => p.name === name) ?? {
      name,
      model: name === info.llm_provider ? info.llm_model : "",
      configured: true,
      is_remote: name === info.llm_provider ? info.llm_is_remote : name === "grok",
      is_default: !choice,
      selectable: name !== "mock",
    }
  );
}

export function ProviderSelector({
  info,
  value,
  onChange,
  disabled,
}: {
  info: Info | null;
  value: ProviderChoice;
  onChange: (value: ProviderChoice) => void;
  disabled?: boolean;
}) {
  const providers = selectableProviders(info);
  const defaultName = info?.default_llm_provider ?? info?.llm_provider ?? "";
  return (
    <label className="field-inline">
      <span className="small muted">Model</span>
      <select
        aria-label="LLM provider"
        value={value}
        disabled={disabled || !info}
        onChange={(e) => onChange(e.target.value as ProviderChoice)}
      >
        <option value="">Default ({PROVIDER_LABEL[defaultName] ?? defaultName})</option>
        {providers.map((p) => (
          <option key={p.name} value={p.name} disabled={!p.configured}>
            {PROVIDER_LABEL[p.name] ?? p.name}
            {p.model ? ` · ${p.model}` : ""}
            {p.configured ? "" : " (not configured)"}
          </option>
        ))}
      </select>
    </label>
  );
}
