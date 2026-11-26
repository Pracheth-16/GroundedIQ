"""Deterministic feature-hashing embedder (lexical, *not* semantic).

Purpose: offline unit/integration tests and environments where downloading model weights
is impossible. Each text is tokenised into lowercase word unigrams and bigrams, each
feature is hashed (BLAKE2b) to a signed bucket, counts are log-scaled and the result is
L2-normalised. Cosine similarity therefore measures weighted token overlap.

It is intentionally simple and fully reproducible across machines. Retrieval quality
numbers measured with it say nothing about a neural embedding model.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

from groundediq.embeddings.base import validate_vectors

_TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "does",
        "do",
        "can",
        "should",
        "my",
        "our",
        "your",
    ]
)


def _features(text: str) -> Counter[str]:
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]
    feats: Counter[str] = Counter(tokens)
    feats.update(f"{a} {b}" for a, b in pairwise(tokens))
    return feats


class HashingEmbeddingProvider:
    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be >= 8")
        self._dims = dimensions

    @property
    def model_id(self) -> str:
        return f"hash-v1:{self._dims}"

    @property
    def dimensions(self) -> int:
        return self._dims

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        for feat, count in _features(text).items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self._dims
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vec[index] += sign * (1.0 + math.log(count))
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return validate_vectors([self._embed(t) for t in texts], self._dims, len(texts))

    def embed_query(self, text: str) -> list[float]:
        return validate_vectors([self._embed(text)], self._dims, 1)[0]
