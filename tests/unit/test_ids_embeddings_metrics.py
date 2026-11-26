from __future__ import annotations

import math
import uuid

import pytest

from groundediq.embeddings.base import validate_vectors
from groundediq.embeddings.fastembed_provider import FastEmbedProvider
from groundediq.embeddings.hashing import HashingEmbeddingProvider
from groundediq.errors import ConfigurationError, EmbeddingError
from groundediq.evaluation.metrics import (
    best_threshold,
    key_fact_coverage,
    recall_at_k,
    reciprocal_rank,
)
from groundediq.ids import chunk_id_for, document_id_for, sha256_text, source_id_for


# --- ids & hashing ----------------------------------------------------------------------
def test_ids_are_deterministic_uuid5() -> None:
    s1, s2 = source_id_for("seed-docs"), source_id_for("seed-docs")
    assert s1 == s2 and s1.version == 5
    d = document_id_for(s1, "api.md")
    assert d == document_id_for(s1, "api.md")
    assert d != document_id_for(s1, "API.md")
    assert d != document_id_for(source_id_for("other"), "api.md")
    assert chunk_id_for(d, 0, "h") != chunk_id_for(d, 1, "h")
    assert chunk_id_for(d, 0, "h") != chunk_id_for(d, 0, "h2")


def test_known_source_id_is_stable_across_installs() -> None:
    # Pinned so evaluation IDs stay reproducible; changing NAMESPACE breaks this.
    assert source_id_for("seed-docs") == uuid.UUID("fe3c53ce-29cb-5ba7-a550-10b7c711df2e")


def test_sha256_text() -> None:
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# --- embeddings -------------------------------------------------------------------------
def test_hashing_embedder_is_deterministic_normalised_and_sized() -> None:
    emb = HashingEmbeddingProvider(64)
    a = emb.embed_query("coordinator lease renewal")
    b = emb.embed_documents(["coordinator lease renewal"])[0]
    assert a == b
    assert len(a) == 64
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0, rel_tol=1e-9)
    assert emb.model_id == "hash-v1:64"


def test_hashing_embedder_similarity_reflects_overlap() -> None:
    emb = HashingEmbeddingProvider(384)
    q = emb.embed_query("worker heartbeat interval")
    near = emb.embed_documents(["Workers send a heartbeat every 10 seconds; heartbeat interval"])[0]
    far = emb.embed_documents(["Sourdough bread needs flour and water"])[0]
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_validate_vectors_rejects_bad_dimension_count_and_nan() -> None:
    with pytest.raises(EmbeddingError, match="dimension"):
        validate_vectors([[1.0, 0.0]], expected=3, count=1)
    with pytest.raises(EmbeddingError, match="count"):
        validate_vectors([[1.0, 0.0, 0.0]], expected=3, count=2)
    with pytest.raises(EmbeddingError, match="non-finite"):
        validate_vectors([[float("nan"), 0.0, 0.0]], expected=3, count=1)


def test_fastembed_provider_checks_model_and_dimensions_without_download() -> None:
    p = FastEmbedProvider("BAAI/bge-small-en-v1.5", 384)
    assert p.model_id == "fastembed:BAAI/bge-small-en-v1.5:384"
    with pytest.raises(ConfigurationError, match="produces 384"):
        FastEmbedProvider("BAAI/bge-small-en-v1.5", 768)
    with pytest.raises(ConfigurationError, match="does not support"):
        FastEmbedProvider("not/a-real-model", 384)


# --- metrics ----------------------------------------------------------------------------
def test_recall_and_reciprocal_rank() -> None:
    retrieved = ["d2", "d1", "d3", "d1"]
    assert recall_at_k(retrieved, ["d1", "d4"], k=3) == 0.5
    assert recall_at_k(retrieved, ["d1"], k=1) == 0.0
    assert reciprocal_rank(retrieved, ["d1"], k=5) == 0.5
    assert reciprocal_rank(retrieved, ["d9"], k=5) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(retrieved, [], k=3)


def test_best_threshold_separates_scores() -> None:
    t, acc = best_threshold([0.8, 0.7, 0.9], [0.2, 0.3])
    assert t is not None and 0.3 < t < 0.7
    assert acc == 1.0
    assert best_threshold([], [0.1]) == (None, None)


def test_key_fact_coverage() -> None:
    assert key_fact_coverage(["7400", "gRPC"], "Port 7400 for grpc") == 1.0
    assert key_fact_coverage(["a", "b"], "only a") == 0.5
    assert key_fact_coverage([], "x") is None
