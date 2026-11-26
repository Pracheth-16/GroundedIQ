"""Grounded answer generation with citation validation and abstention.

Pipeline:
1. Retrieve evidence. If nothing is retrieved, or the best cosine similarity is below
   RETRIEVAL_MIN_SCORE, abstain **without calling the LLM**.
2. Ask the LLM for a JSON answer (question + fenced, untrusted evidence).
3. Parse and schema-validate the output. Unknown fields (e.g. an attempted
   ``tool_call``) are recorded and ignored; nothing in model output is ever executed.
4. Keep only citations whose ``chunk_id`` is in *this request's* retrieval results.
   Citation metadata (document, path, lines) is copied from the retrieval results,
   never from the model. Quotes are kept only if they are an exact
   (whitespace-normalised) substring of the cited chunk.
5. If the model abstains, or no valid citation survives, return an abstention.

A valid citation proves the cited chunk exists and was retrieved; it does not prove the
chunk supports every claim in the answer. That is measured separately in evaluation.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from groundediq.config import Settings
from groundediq.generation.prompt import ANSWER_SCHEMA, build_messages
from groundediq.llm.base import LLMProvider
from groundediq.logging_setup import get_logger
from groundediq.retrieval.service import RetrievalService, RetrievedChunk, SearchResult

log = get_logger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find sufficient evidence in the indexed knowledge base to answer this "
    "question reliably."
)

AbstentionReason = Literal[
    "no_results",
    "low_similarity",
    "model_abstained",
    "invalid_model_output",
    "no_valid_citations",
]


class _ModelCitation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str = Field(max_length=64)
    quote: str = Field(default="", max_length=2000)


class _ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="allow")
    answer: str = Field(default="", max_length=8000)
    insufficient_evidence: bool
    citations: list[_ModelCitation] = Field(default_factory=list, max_length=20)


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    document_id: str
    source_id: str
    path: str
    start_line: int
    end_line: int
    heading_context: str | None
    quoted_evidence: str | None
    quote_verified: bool


@dataclass
class GroundingReport:
    citations_proposed: int = 0
    citations_valid: int = 0
    rejected: list[dict[str, str]] = field(default_factory=list)
    ignored_fields: list[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    question: str
    answer: str
    insufficient_evidence: bool
    citations: list[Citation]
    abstention_reason: AbstentionReason | None
    retrieval_mode: str
    top_similarity: float | None
    min_score: float
    evidence: list[RetrievedChunk]
    provider: str
    model: str
    grounding: GroundingReport
    requested_provider: str | None = None
    llm_called: bool = False
    source_id: str | None = None
    index_commit_sha: str | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    q = _normalize(quote)
    if len(q) < 3:
        return False
    hay = _normalize(chunk_text)
    if q in hay:
        return True
    # Evidence was shown with delimiter sequences escaped; accept the escaped form too.
    return q.replace("&lt;", "<") in hay


def parse_model_output(raw: str) -> _ModelAnswer:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    return _ModelAnswer.model_validate(data)


def validate_citations(
    proposed: list[_ModelCitation],
    evidence: list[RetrievedChunk],
    *,
    source_id: str | None = None,
) -> tuple[list[Citation], GroundingReport]:
    """Keep only citations of chunks retrieved for *this* request (and, when the request
    was scoped, belonging to the requested source)."""
    by_id = {c.chunk_id: c for c in evidence}
    report = GroundingReport(citations_proposed=len(proposed))
    valid: list[Citation] = []
    seen: set[tuple[str, str | None]] = set()
    for cite in proposed:
        try:
            canonical = str(uuid.UUID(cite.chunk_id))
        except ValueError:
            report.rejected.append({"chunk_id": cite.chunk_id[:64], "reason": "malformed id"})
            continue
        chunk = by_id.get(canonical)
        if chunk is None:
            report.rejected.append({"chunk_id": canonical, "reason": "not in retrieved evidence"})
            continue
        if source_id is not None and chunk.source_id != source_id:
            report.rejected.append({"chunk_id": canonical, "reason": "outside requested source"})
            continue
        verified = quote_in_chunk(cite.quote, chunk.text)
        quote = _normalize(cite.quote) if verified else None
        if not verified:
            report.rejected.append({"chunk_id": canonical, "reason": "quote not found in chunk"})
            # The chunk reference is real, but we never surface an unverified quote.
        key = (canonical, quote)
        if key in seen:
            continue
        seen.add(key)
        valid.append(
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source_id=chunk.source_id,
                path=chunk.path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                heading_context=chunk.heading_context,
                quoted_evidence=quote,
                quote_verified=verified,
            )
        )
    report.citations_valid = sum(1 for c in valid if c.quote_verified)
    return valid, report


class AnswerService:
    """Grounded answering. ``llm`` given to ``__init__`` is the default provider; callers may
    pass a different provider per call (runtime selection) without mutating this object."""

    def __init__(self, retrieval: RetrievalService, llm: LLMProvider, settings: Settings) -> None:
        self._retrieval = retrieval
        self._llm = llm
        self._settings = settings

    @property
    def default_llm(self) -> LLMProvider:
        return self._llm

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        source_id: uuid.UUID | None = None,
        mode: str | None = None,
        llm: LLMProvider | None = None,
        requested_provider: str | None = None,
    ) -> AnswerResult:
        search = self._retrieval.search(question, top_k=top_k, source_id=source_id, mode=mode)
        return self.answer_from_search(search, llm=llm, requested_provider=requested_provider)

    def answer_from_search(
        self,
        search: SearchResult,
        *,
        llm: LLMProvider | None = None,
        requested_provider: str | None = None,
    ) -> AnswerResult:
        provider = llm if llm is not None else self._llm
        threshold = self._settings.retrieval_min_score
        scope = search.source_id

        # Defence in depth: retrieval already filters by source inside SQL. Anything else
        # here would be a bug, so it is dropped and logged rather than shown to the model.
        results = search.results
        if scope is not None:
            foreign = [r for r in results if r.source_id != scope]
            if foreign:
                log.error("scoped_retrieval_returned_foreign_chunks", count=len(foreign))
                results = [r for r in results if r.source_id == scope]
        top = max((r.similarity for r in results), default=None)

        def result(
            *,
            answer: str,
            insufficient: bool,
            citations: list[Citation],
            reason: AbstentionReason | None,
            evidence: list[RetrievedChunk],
            grounding: GroundingReport,
            called: bool,
        ) -> AnswerResult:
            return AnswerResult(
                question=search.query,
                answer=answer,
                insufficient_evidence=insufficient,
                citations=citations,
                abstention_reason=reason,
                retrieval_mode=search.mode,
                top_similarity=top,
                min_score=threshold,
                evidence=evidence,
                provider=provider.name,
                model=provider.model,
                grounding=grounding,
                requested_provider=requested_provider,
                llm_called=called,
                source_id=scope,
                index_commit_sha=search.index_commit_sha,
            )

        def abstain(
            reason: AbstentionReason,
            grounding: GroundingReport | None = None,
            *,
            called: bool,
        ) -> AnswerResult:
            log.info("answer_abstained", reason=reason, top_similarity=top, llm_called=called)
            return result(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                insufficient=True,
                citations=[],
                reason=reason,
                evidence=results,
                grounding=grounding or GroundingReport(),
                called=called,
            )

        if not results:
            return abstain("no_results", called=False)
        if top is None or top < threshold:
            return abstain("low_similarity", called=False)

        # Only evidence that clears the threshold is shown to the model.
        evidence = [r for r in results if r.similarity >= threshold]
        messages = build_messages(search.query, evidence)
        raw = provider.generate_json(messages, ANSWER_SCHEMA)

        try:
            parsed = parse_model_output(raw)
        except (ValueError, ValidationError) as exc:
            log.warning("model_output_invalid", error=type(exc).__name__)
            return abstain("invalid_model_output", called=True)

        ignored = sorted((parsed.model_extra or {}).keys())
        if ignored:
            log.warning("model_output_unexpected_fields_ignored", fields=ignored)

        if parsed.insufficient_evidence:
            report = GroundingReport(ignored_fields=ignored)
            return abstain("model_abstained", report, called=True)

        citations, report = validate_citations(parsed.citations, evidence, source_id=scope)
        report.ignored_fields = ignored
        if report.citations_valid == 0 or not parsed.answer.strip():
            return abstain("no_valid_citations", report, called=True)

        return result(
            answer=parsed.answer.strip(),
            insufficient=False,
            citations=citations,
            reason=None,
            evidence=evidence,
            grounding=report,
            called=True,
        )
