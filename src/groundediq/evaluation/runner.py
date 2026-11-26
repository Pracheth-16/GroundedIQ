"""Evaluation runner: retrieval relevance, abstention, citation correctness, grounding.

The four concerns are reported separately:
1. Retrieval relevance        - Recall@k, Hit@k, MRR (document-level)
2. Citation referential check - cited chunk exists in DB and its metadata matches
3. Citation support/grounding - cited chunks contain the expected key facts; quotes verified
4. Answer quality proxy       - expected key facts appear in the answer text (crude)
Only (1) and the threshold-based abstention check run without an LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from sqlalchemy import select, text

from groundediq.config import Settings, get_settings
from groundediq.db.models import Chunk, Document, RevisionDocument, Source
from groundediq.db.session import session_scope
from groundediq.evaluation.metrics import (
    best_threshold,
    key_fact_coverage,
    mean,
    recall_at_k,
    reciprocal_rank,
)
from groundediq.ids import document_id_for, source_id_for
from groundediq.services import AppServices, build_services


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    answerable: bool
    expected_documents: list[str]  # "source-name:relative/path.md"
    expected_key_facts: list[str] = field(default_factory=list)
    category: str = "general"
    rationale: str = ""

    def expected_doc_ids(self) -> list[str]:
        out = []
        for ref in self.expected_documents:
            source, _, path = ref.partition(":")
            out.append(str(document_id_for(source_id_for(source), path)))
        return out


def load_dataset(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    ids: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        case = EvalCase(
            id=raw["id"],
            question=raw["question"],
            answerable=bool(raw["answerable"]),
            expected_documents=list(raw.get("expected_documents", [])),
            expected_key_facts=list(raw.get("expected_key_facts", [])),
            category=raw.get("category", "general"),
            rationale=raw.get("rationale", ""),
        )
        if case.id in ids:
            raise ValueError(f"duplicate case id {case.id} (line {lineno})")
        if case.answerable and not case.expected_documents:
            raise ValueError(f"answerable case {case.id} needs expected_documents")
        ids.add(case.id)
        cases.append(case)
    return cases


def _versions(services: AppServices) -> dict[str, Any]:
    pkgs: dict[str, str | None] = {}
    for name in ("mcp", "fastapi", "sqlalchemy", "pgvector", "fastembed", "psycopg"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    with session_scope(services.session_factory) as session:
        pg = session.execute(text("SHOW server_version")).scalar_one()
        vec = session.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
    return {
        "python": platform.python_version(),
        "postgres": pg,
        "pgvector_extension": vec,
        "packages": pkgs,
    }


def _check_indexed(services: AppServices, cases: list[EvalCase]) -> list[str]:
    wanted = {d for c in cases for d in c.expected_doc_ids()}
    with session_scope(services.session_factory) as session:
        # Expected documents must be part of a *published* revision (logical IDs).
        present = {
            str(i)
            for i in session.scalars(
                select(Document.logical_id)
                .join(RevisionDocument, RevisionDocument.document_id == Document.id)
                .join(Source, Source.published_revision_id == RevisionDocument.revision_id)
                .where(Document.logical_id.in_([uuid.UUID(w) for w in wanted]))
            )
        }
    return sorted(wanted - present)


def _citation_matches_db(services: AppServices, citation: Any) -> bool:
    with session_scope(services.session_factory) as session:
        row = session.execute(
            select(Chunk, Document.relative_path, Document.logical_id)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id == uuid.UUID(citation["chunk_id"]))
        ).first()
    if row is None:
        return False
    chunk, path, logical_id = row
    return bool(
        str(logical_id) == citation["document_id"]
        and str(chunk.source_id) == citation["source_id"]
        and path == citation["path"]
        and chunk.start_line == citation["start_line"]
        and chunk.end_line == citation["end_line"]
    )


def evaluate_mode(
    services: AppServices, cases: list[EvalCase], mode: str, k: int, with_answers: bool
) -> dict[str, Any]:
    settings = services.settings
    threshold = settings.retrieval_min_score
    per_case: list[dict[str, Any]] = []
    recalls, rrs, hits = [], [], []
    ans_scores, unans_scores = [], []
    abst_correct_retrieval: list[bool] = []
    answer_rows: list[dict[str, Any]] = []

    for case in cases:
        search = services.retrieval.search(case.question, top_k=k, mode=mode)
        docs = [r.document_id for r in search.results]
        top = search.top_similarity if search.top_similarity is not None else -1.0
        row: dict[str, Any] = {
            "id": case.id,
            "category": case.category,
            "answerable": case.answerable,
            "top_similarity": round(top, 4),
            "retrieved": [
                f"{r.source_name}:{r.path}#L{r.start_line}-{r.end_line}" for r in search.results
            ],
        }
        if case.answerable:
            expected = case.expected_doc_ids()
            rc = recall_at_k(docs, expected, k)
            rr = reciprocal_rank(docs, expected, k)
            recalls.append(rc)
            rrs.append(rr)
            hits.append(1.0 if rr > 0 else 0.0)
            ans_scores.append(top)
            row.update({"recall_at_k": rc, "reciprocal_rank": rr})
            abst_correct_retrieval.append(top >= threshold)
        else:
            unans_scores.append(top)
            abst_correct_retrieval.append(top < threshold)

        if with_answers and services.answers is not None:
            result: dict[str, Any] = services.answers.answer_from_search(search).as_dict()
            cites = result["citations"]
            cited_text = " ".join(
                r.text for r in search.results if r.chunk_id in {c["chunk_id"] for c in cites}
            )
            expected_ids = set(case.expected_doc_ids())
            answered = not result["insufficient_evidence"]
            arow = {
                "id": case.id,
                "answerable": case.answerable,
                "abstained": not answered,
                "abstention_reason": result["abstention_reason"],
                "abstention_correct": answered == case.answerable,
                "citations": len(cites),
                "citations_db_match": [_citation_matches_db(services, c) for c in cites],
                "quotes_verified": [c["quote_verified"] for c in cites],
                "cites_expected_doc": bool(expected_ids & {c["document_id"] for c in cites})
                if case.answerable
                else None,
                "key_fact_support": key_fact_coverage(case.expected_key_facts, cited_text)
                if answered
                else None,
                "key_fact_in_answer": key_fact_coverage(case.expected_key_facts, result["answer"])
                if answered
                else None,
                "answer": result["answer"][:500],
            }
            answer_rows.append(arow)
            row["answer"] = arow
        per_case.append(row)

    t, bacc = best_threshold(ans_scores, unans_scores)
    summary: dict[str, Any] = {
        "mode": mode,
        "k": k,
        "cases": len(cases),
        "answerable": sum(c.answerable for c in cases),
        "unanswerable": sum(not c.answerable for c in cases),
        "recall_at_k": mean(recalls),
        "hit_rate_at_k": mean(hits),
        "mrr": mean(rrs),
        "threshold": threshold,
        "threshold_abstention_accuracy": mean([1.0 if x else 0.0 for x in abst_correct_retrieval]),
        "mean_top1_similarity_answerable": mean(ans_scores),
        "mean_top1_similarity_unanswerable": mean(unans_scores),
        "suggested_threshold_fitted_on_this_dataset": t,
        "suggested_threshold_balanced_accuracy_optimistic": bacc,
    }
    if answer_rows:
        all_cites = [m for r in answer_rows for m in r["citations_db_match"]]
        all_quotes = [q for r in answer_rows for q in r["quotes_verified"]]
        answered_ans = [r for r in answer_rows if r["answerable"] and not r["abstained"]]
        summary["answers"] = {
            "abstention_accuracy": mean(
                [1.0 if r["abstention_correct"] else 0.0 for r in answer_rows]
            ),
            "answerable_answered_rate": mean(
                [0.0 if r["abstained"] else 1.0 for r in answer_rows if r["answerable"]]
            ),
            "unanswerable_abstained_rate": mean(
                [1.0 if r["abstained"] else 0.0 for r in answer_rows if not r["answerable"]]
            ),
            "citations_total": len(all_cites),
            "citation_referential_correctness": mean([1.0 if m else 0.0 for m in all_cites]),
            "quote_verified_rate": mean([1.0 if q else 0.0 for q in all_quotes]),
            "citation_coverage_expected_doc": mean(
                [1.0 if r["cites_expected_doc"] else 0.0 for r in answered_ans]
            ),
            "key_fact_support_in_cited_chunks": mean(
                [r["key_fact_support"] for r in answered_ans if r["key_fact_support"] is not None]
            ),
            "key_fact_in_answer_text": mean(
                [
                    r["key_fact_in_answer"]
                    for r in answered_ans
                    if r["key_fact_in_answer"] is not None
                ]
            ),
        }
    return {"summary": summary, "cases": per_case}


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["configuration"]
    lines = [
        f"# Evaluation run {report['run_id']}",
        "",
        f"- Date (UTC): {report['timestamp']}",
        f"- Dataset: `{cfg['dataset']}` (sha256 `{cfg['dataset_sha256'][:12]}`), "
        f"{cfg['cases']} cases ({cfg['answerable']} answerable, {cfg['unanswerable']} unanswerable)",
        f"- Embedding model: `{cfg['embedding_model']}`",
        f"- LLM: {cfg['llm']}",
        f"- Chunking: size={cfg['chunk_size']} overlap={cfg['chunk_overlap']}; "
        f"RETRIEVAL_MIN_SCORE={cfg['min_score']}",
        f"- Versions: {json.dumps(report['versions'])}",
        "",
        "## Retrieval",
        "",
        "| mode | k | Recall@k | Hit@k | MRR | threshold abstention acc. | mean top-1 sim (ans / unans) | fitted threshold (optimistic bal. acc.) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for res in report["results"]:
        s = res["summary"]
        lines.append(
            f"| {s['mode']} | {s['k']} | {_fmt(s['recall_at_k'])} | {_fmt(s['hit_rate_at_k'])} | "
            f"{_fmt(s['mrr'])} | {_fmt(s['threshold_abstention_accuracy'])} | "
            f"{_fmt(s['mean_top1_similarity_answerable'])} / {_fmt(s['mean_top1_similarity_unanswerable'])} | "
            f"{_fmt(s['suggested_threshold_fitted_on_this_dataset'])} ({_fmt(s['suggested_threshold_balanced_accuracy_optimistic'])}) |"
        )
    if any("answers" in r["summary"] for r in report["results"]):
        lines += [
            "",
            "## Answers",
            "",
            "| mode | abstention acc. | answerable answered | unanswerable abstained | citations | citation ref. correct | quotes verified | cites expected doc | key facts in cited chunks | key facts in answer |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for res in report["results"]:
            a = res["summary"].get("answers")
            if not a:
                continue
            lines.append(
                f"| {res['summary']['mode']} | {_fmt(a['abstention_accuracy'])} | {_fmt(a['answerable_answered_rate'])} | "
                f"{_fmt(a['unanswerable_abstained_rate'])} | {a['citations_total']} | "
                f"{_fmt(a['citation_referential_correctness'])} | {_fmt(a['quote_verified_rate'])} | "
                f"{_fmt(a['citation_coverage_expected_doc'])} | {_fmt(a['key_fact_support_in_cited_chunks'])} | "
                f"{_fmt(a['key_fact_in_answer_text'])} |"
            )
    lines += [
        "",
        "## Per-case retrieval",
        "",
        "| case | mode | answerable | top-1 sim | recall@k | RR |",
        "|---|---|---|---|---|---|",
    ]
    for res in report["results"]:
        for c in res["cases"]:
            lines.append(
                f"| {c['id']} | {res['summary']['mode']} | {c['answerable']} | {c['top_similarity']} | "
                f"{_fmt(c.get('recall_at_k'))} | {_fmt(c.get('reciprocal_rank'))} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    settings: Settings,
    dataset: str,
    modes: list[str],
    k: int,
    with_answers: bool,
    services: AppServices | None = None,
) -> dict[str, Any]:
    owned = services is None
    services = services or build_services(settings, with_llm=with_answers)
    try:
        cases = load_dataset(dataset)
        missing = _check_indexed(services, cases)
        if missing:
            raise RuntimeError(
                f"{len(missing)} expected documents are not indexed; run `groundediq index` first"
            )
        llm = services.llm
        report = {
            "run_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "configuration": {
                "dataset": dataset,
                "dataset_sha256": hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
                "cases": len(cases),
                "answerable": sum(c.answerable for c in cases),
                "unanswerable": sum(not c.answerable for c in cases),
                "embedding_model": services.embedder.model_id,
                "llm": f"{llm.name}:{llm.model}" if (with_answers and llm) else "not used",
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "min_score": settings.retrieval_min_score,
                "k": k,
            },
            "versions": _versions(services),
            "results": [evaluate_mode(services, cases, m, k, with_answers) for m in modes],
        }
        return report
    finally:
        if owned:
            services.close()


def run_cli(args: argparse.Namespace) -> int:
    settings = get_settings()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    report = run_evaluation(settings, args.dataset, modes, args.k, args.with_answers)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"eval-{report['run_id']}"
    base.with_suffix(".json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    md = render_markdown(report)
    base.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {base}.json and {base}.md", file=sys.stderr)
    return 0
