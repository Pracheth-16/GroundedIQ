"""End-to-end demo against a running GroundedIQ stack.

Steps: check the API -> index the sample source (CLI) -> semantic search -> grounded
answer with citations -> an unanswerable question that must abstain.

Usage (from the repository root, with the API running):
    uv run python scripts/demo.py
    uv run python scripts/demo.py --api http://127.0.0.1:8000 --skip-index

Works with LLM_PROVIDER=ollama or mock; no Grok key is needed unless you chose grok.
Nothing here is simulated: every value printed comes from a real API response, and any
failure is reported as a failure.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from typing import Any

import httpx

ANSWERABLE = "How long is the coordinator leader lease valid, and how often is it renewed?"
UNANSWERABLE = "How do I configure Kubernetes autoscaling for Tessera workers?"


def heading(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 70 - len(text)))


def fail(message: str) -> int:
    print(f"\n[demo] FAILED: {message}", file=sys.stderr)
    return 1


def call(client: httpx.Client, method: str, path: str, **kw: Any) -> dict[str, Any]:
    resp = client.request(method, path, **kw)
    if resp.status_code >= 400:
        try:
            err = resp.json().get("error", {})
        except ValueError:
            err = {}
        msg = err.get("message", resp.text[:200])
        raise RuntimeError(f"{method} {path} -> HTTP {resp.status_code}: {msg}")
    data: dict[str, Any] = resp.json()
    return data


def show_answer(result: dict[str, Any]) -> None:
    if result["insufficient_evidence"]:
        print(f"ABSTAINED ({result['abstention_reason']}): {result['answer']}")
        print(f"  best similarity={result['top_similarity']} threshold={result['min_score']}")
        return
    print(textwrap.fill(result["answer"], 88))
    print(f"\n  provider={result['provider']} model={result['model']}")
    for i, c in enumerate(result["citations"], 1):
        loc = f"{c['path']}:L{c['start_line']}-{c['end_line']}"
        print(f"  [{i}] {loc}  verified={c['quote_verified']}")
        if c["quoted_evidence"]:
            print(textwrap.indent(textwrap.fill(f'"{c["quoted_evidence"]}"', 84), "      "))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--skip-index", action="store_true")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.api, timeout=180.0)

    heading("1. Service availability")
    try:
        print("health:", call(client, "GET", "/health"))
    except (httpx.HTTPError, RuntimeError) as exc:
        return fail(
            f"API not reachable at {args.api} ({exc}). Start it with `uv run groundediq-api`."
        )
    ready = client.get("/ready").json()
    print("ready:", ready["status"])
    print(json.dumps(ready["checks"], indent=2))
    info = call(client, "GET", "/api/info")
    print(f"LLM: {info['llm_provider']} ({info['llm_model']}), remote={info['llm_is_remote']}")
    print(f"Embeddings: {info['embedding_model']}  threshold={info['min_score']}")

    if not args.skip_index:
        heading("2. Index the sample source (incremental)")
        proc = subprocess.run(
            ["groundediq", "index", "--source", "seed-docs"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(proc.stderr[-2000:], file=sys.stderr)
            return fail("indexing failed (is the database migrated? `uv run groundediq migrate`)")
        for report in json.loads(proc.stdout):
            keys = ("status", "discovered", "added", "changed", "unchanged", "deleted", "failed")
            print({k: report[k] for k in keys})

    heading("3. Semantic search")
    try:
        search = call(client, "POST", "/api/search", json={"query": ANSWERABLE, "top_k": 3})
    except RuntimeError as exc:
        return fail(str(exc))
    for r in search["results"]:
        print(
            f"  #{r['rank']} sim={r['similarity']:.3f}  "
            f"{r['path']}:L{r['start_line']}-{r['end_line']}  [{r['heading_context']}]"
        )
    if not search["results"]:
        return fail("no results: is the index empty?")

    heading("4. Grounded answer")
    print(f"Q: {ANSWERABLE}\n")
    try:
        show_answer(call(client, "POST", "/api/ask", json={"question": ANSWERABLE}))
    except RuntimeError as exc:
        return fail(f"{exc}\n(For Ollama: is `ollama serve` running and the model pulled?)")

    heading("5. Unanswerable question (expected: abstain)")
    print(f"Q: {UNANSWERABLE}\n")
    try:
        show_answer(call(client, "POST", "/api/ask", json={"question": UNANSWERABLE}))
    except RuntimeError as exc:
        return fail(str(exc))

    print("\n[demo] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
