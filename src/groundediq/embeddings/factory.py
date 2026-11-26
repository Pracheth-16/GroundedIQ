"""Construct the configured embedding provider."""

from __future__ import annotations

from groundediq.config import Settings
from groundediq.embeddings.base import EmbeddingProvider
from groundediq.embeddings.fastembed_provider import FastEmbedProvider
from groundediq.embeddings.hashing import HashingEmbeddingProvider


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "hash":
        return HashingEmbeddingProvider(settings.embedding_dimensions)
    return FastEmbedProvider(
        settings.embedding_model,
        settings.embedding_dimensions,
        cache_dir=settings.embedding_cache_dir,
        threads=settings.embedding_threads,
        batch_size=settings.embedding_batch_size,
    )
