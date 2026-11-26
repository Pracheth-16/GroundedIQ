"""Local neural embeddings via fastembed (ONNX Runtime, CPU, no PyTorch).

Default model: ``BAAI/bge-small-en-v1.5`` (384 dimensions, MIT licence, ~67 MB quantised
ONNX weights downloaded from Hugging Face on first use into EMBEDDING_CACHE_DIR).
``query_embed`` applies the model's recommended query instruction prefix, while
``passage_embed`` embeds documents without it.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from groundediq.embeddings.base import validate_vectors
from groundediq.errors import ConfigurationError, EmbeddingError


class FastEmbedProvider:
    def __init__(
        self,
        model_name: str,
        dimensions: int,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._dims = dimensions
        self._cache_dir = cache_dir
        self._threads = threads
        self._batch_size = batch_size
        self._model: Any = None
        self._lock = threading.Lock()
        self._check_supported()

    def _check_supported(self) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - dependency is required
            raise ConfigurationError("fastembed is not installed") from exc
        supported = {m["model"]: m for m in TextEmbedding.list_supported_models()}
        meta = supported.get(self._model_name)
        if meta is None:
            raise ConfigurationError(f"fastembed does not support model {self._model_name!r}")
        if int(meta["dim"]) != self._dims:
            raise ConfigurationError(
                f"EMBEDDING_DIMENSIONS={self._dims} but {self._model_name} produces {meta['dim']}"
            )

    @property
    def model_id(self) -> str:
        return f"fastembed:{self._model_name}:{self._dims}"

    @property
    def dimensions(self) -> int:
        return self._dims

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                try:
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=self._cache_dir,
                        threads=self._threads,
                    )
                except Exception as exc:  # network/disk/onnx errors surface many types
                    raise EmbeddingError(
                        f"could not load embedding model {self._model_name}: {type(exc).__name__}",
                        public_message=(
                            "The embedding model could not be loaded. On first use it must be "
                            "downloaded from Hugging Face; check network access and "
                            "EMBEDDING_CACHE_DIR."
                        ),
                    ) from exc
            return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            vectors = list(model.passage_embed(list(texts), batch_size=self._batch_size))
        except Exception as exc:
            raise EmbeddingError(f"embedding failed: {type(exc).__name__}") from exc
        return validate_vectors(vectors, self._dims, len(texts))

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        try:
            vectors = list(model.query_embed(text))
        except Exception as exc:
            raise EmbeddingError(f"query embedding failed: {type(exc).__name__}") from exc
        return validate_vectors(vectors, self._dims, 1)[0]
