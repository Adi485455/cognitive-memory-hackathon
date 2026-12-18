"""Local embedding generation for cognitive memory retrieval."""

from __future__ import annotations

from functools import lru_cache
from threading import RLock

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION = 384


class EmbeddingService:
    """Generate normalized semantic embeddings for memory content."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._lock = RLock()

    def _get_model(self) -> SentenceTransformer:
        """Load the model lazily when embeddings are first requested."""
        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(self.model_name)
            return self._model

    def embed(self, text: str) -> list[float]:
        """Convert one non-empty text into a normalized vector."""
        if not text.strip():
            raise ValueError("Cannot generate an embedding for empty text")

        model = self._get_model()

        with self._lock:
            vector = model.encode(
                text,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

        result = np.asarray(vector, dtype=np.float32)

        if result.ndim != 1:
            raise ValueError("Expected a one-dimensional embedding")

        if result.size != DEFAULT_EMBEDDING_DIMENSION:
            raise ValueError(
                "Unexpected embedding dimension: "
                f"expected {DEFAULT_EMBEDDING_DIMENSION}, "
                f"got {result.size}"
            )

        if not np.isfinite(result).all():
            raise ValueError("Embedding contains non-finite values")

        return result.tolist()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return the process-wide embedding service."""
    return EmbeddingService()