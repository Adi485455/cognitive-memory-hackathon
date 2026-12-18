"""Unit tests for local memory embedding generation."""

import numpy as np
import pytest

from memory_engine.storage.embeddings import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
    EmbeddingService,
)


class FakeEmbeddingModel:
    """Fake sentence-transformer model for deterministic tests."""

    def __init__(self, vector=None):
        self.vector = (
            np.ones(DEFAULT_EMBEDDING_DIMENSION, dtype=np.float32)
            if vector is None
            else np.asarray(vector)
        )
        self.calls = []

    def encode(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return self.vector


def test_embedding_service_loads_model_lazily(monkeypatch):
    created = []

    def fake_model_factory(model_name):
        created.append(model_name)
        return FakeEmbeddingModel()

    monkeypatch.setattr(
        "memory_engine.storage.embeddings.SentenceTransformer",
        fake_model_factory,
    )

    service = EmbeddingService()

    assert created == []

    vector = service.embed("Remember this preference")

    assert created == [DEFAULT_MODEL_NAME]
    assert len(vector) == DEFAULT_EMBEDDING_DIMENSION


def test_embedding_returns_finite_float_values(monkeypatch):
    model = FakeEmbeddingModel()

    monkeypatch.setattr(
        "memory_engine.storage.embeddings.SentenceTransformer",
        lambda _: model,
    )

    vector = EmbeddingService().embed("Python is useful")

    assert len(vector) == DEFAULT_EMBEDDING_DIMENSION
    assert all(isinstance(value, float) for value in vector)
    assert all(np.isfinite(value) for value in vector)


@pytest.mark.parametrize("text", ["", " ", "\n\t"])
def test_embedding_rejects_empty_text(text):
    service = EmbeddingService()

    with pytest.raises(ValueError, match="empty text"):
        service.embed(text)


def test_embedding_rejects_wrong_dimension(monkeypatch):
    model = FakeEmbeddingModel(vector=[0.1, 0.2, 0.3])

    monkeypatch.setattr(
        "memory_engine.storage.embeddings.SentenceTransformer",
        lambda _: model,
    )

    with pytest.raises(ValueError, match="Unexpected embedding dimension"):
        EmbeddingService().embed("A test sentence")


def test_embedding_rejects_non_finite_values(monkeypatch):
    vector = np.ones(DEFAULT_EMBEDDING_DIMENSION, dtype=np.float32)
    vector[0] = np.nan

    model = FakeEmbeddingModel(vector=vector)

    monkeypatch.setattr(
        "memory_engine.storage.embeddings.SentenceTransformer",
        lambda _: model,
    )

    with pytest.raises(ValueError, match="non-finite"):
        EmbeddingService().embed("A test sentence")


def test_embedding_passes_expected_encoding_options(monkeypatch):
    model = FakeEmbeddingModel()

    monkeypatch.setattr(
        "memory_engine.storage.embeddings.SentenceTransformer",
        lambda _: model,
    )

    EmbeddingService().embed("Test sentence")

    _, options = model.calls[0]

    assert options["normalize_embeddings"] is True
    assert options["convert_to_numpy"] is True