"""Embedding provider interface and shared validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from groundediq.errors import EmbeddingError


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Turns text into fixed-length, L2-normalised float vectors."""

    @property
    def model_id(self) -> str:
        """Stable identifier stored alongside every chunk (model + dimension)."""
        ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for indexing (batched)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (some models use a query-specific prefix)."""
        ...


def validate_vectors(
    vectors: Sequence[Sequence[float]], expected: int, count: int
) -> list[list[float]]:
    """Check count, dimension and finiteness; return L2-normalised plain lists."""
    if len(vectors) != count:
        raise EmbeddingError(f"embedding count mismatch: expected {count}, got {len(vectors)}")
    out: list[list[float]] = []
    for vec in vectors:
        values = [float(v) for v in vec]
        if len(values) != expected:
            raise EmbeddingError(
                f"embedding dimension mismatch: expected {expected}, got {len(values)}"
            )
        if not all(math.isfinite(v) for v in values):
            raise EmbeddingError("embedding contains non-finite values")
        norm = math.sqrt(sum(v * v for v in values))
        if norm == 0.0:
            out.append(values)  # zero vector (e.g. empty text); cosine undefined -> score 0
        else:
            out.append([v / norm for v in values])
    return out
