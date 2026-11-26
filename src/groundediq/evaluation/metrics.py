"""Pure metric functions (unit-tested, no I/O).

Relevance is judged at the **document** level: a retrieved chunk is relevant if its
document is one of the case's expected documents.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise


def recall_at_k(retrieved_docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """|expected ∩ distinct docs among the top-k chunks| / |expected|."""
    if not expected:
        raise ValueError("recall is undefined without expected documents")
    top = set(retrieved_docs[:k])
    return len(top & set(expected)) / len(set(expected))


def reciprocal_rank(retrieved_docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1 / rank of the first relevant chunk within the top k (0 if none)."""
    wanted = set(expected)
    for rank, doc in enumerate(retrieved_docs[:k], start=1):
        if doc in wanted:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def best_threshold(
    answerable_scores: Sequence[float], unanswerable_scores: Sequence[float]
) -> tuple[float | None, float | None]:
    """Threshold maximising balanced accuracy of "top-1 similarity >= t means answerable".

    Returns (threshold, balanced_accuracy). Fitted on the evaluation data itself, so the
    accuracy is optimistic; treat it as a calibration starting point, not a result.
    """
    if not answerable_scores or not unanswerable_scores:
        return None, None
    points = sorted(set(answerable_scores) | set(unanswerable_scores))
    candidates = [points[0] - 1e-6] + [(a + b) / 2 for a, b in pairwise(points)]
    candidates.append(points[-1] + 1e-6)
    best_t, best_acc = None, -1.0
    for t in candidates:
        tpr = sum(s >= t for s in answerable_scores) / len(answerable_scores)
        tnr = sum(s < t for s in unanswerable_scores) / len(unanswerable_scores)
        acc = (tpr + tnr) / 2
        if acc > best_acc:
            best_t, best_acc = t, acc
    return (round(best_t, 4) if best_t is not None else None), round(best_acc, 4)


def key_fact_coverage(facts: Sequence[str], text: str) -> float | None:
    if not facts:
        return None
    lowered = text.lower()
    return sum(f.lower() in lowered for f in facts) / len(facts)
