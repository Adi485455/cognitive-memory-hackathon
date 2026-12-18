"""Unit tests for the Qdrant-backed vector index."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from memory_engine.kernel.ids import EvidenceId, MemoryId
from memory_engine.kernel.models import Memory, MemoryStatus, MemoryType
from memory_engine.storage.vector_index import VectorIndex


class FakeEmbeddingService:
    """Deterministic embedding service for vector-index tests."""

    def embed(self, text):
        # Two dimensions of semantic signal, padded to 384 dimensions.
        vector = [0.0] * 384
        vector[0] = 1.0 if "python" in text.lower() else 0.0
        vector[1] = 1.0 if "database" in text.lower() else 0.0

        if vector[0] == 0.0 and vector[1] == 0.0:
            vector[2] = 1.0

        return vector


def make_memory(
    *,
    content="Python backend development",
    scope="user",
    status=MemoryStatus.ACTIVE,
):
    now = datetime.now(timezone.utc)

    return Memory(
        memory_id=MemoryId(value=str(uuid4())),
        content=content,
        memory_type=MemoryType.SEMANTIC,
        evidence_ids=(EvidenceId(value=str(uuid4())),),
        created_at=now,
        updated_at=now,
        learned_at=now,
        status=status,
        scope=scope,
        importance=0.8,
        confidence=0.9,
    )


@pytest.fixture
def vector_index():
    client = QdrantClient(":memory:")

    index = VectorIndex(
        client=client,
        embedding_service=FakeEmbeddingService(),
        collection_name=f"test_{uuid4().hex}",
    )

    yield index

    client.close()


def test_upsert_and_search_returns_memory(vector_index):
    memory = make_memory()

    vector_index.upsert(memory)

    results = vector_index.search(
        "Python development",
        scope="user",
    )

    assert len(results) == 1
    assert results[0]["memory_id"] == str(memory.memory_id)
    assert results[0]["content"] == memory.content
    assert results[0]["status"] == MemoryStatus.ACTIVE.value


def test_search_filters_by_scope(vector_index):
    user_memory = make_memory(scope="user")
    project_memory = make_memory(scope="project")

    vector_index.upsert(user_memory)
    vector_index.upsert(project_memory)

    results = vector_index.search(
        "Python development",
        scope="project",
    )

    assert len(results) == 1
    assert results[0]["memory_id"] == str(project_memory.memory_id)


def test_search_excludes_inactive_memories_by_default(vector_index):
    active = make_memory(status=MemoryStatus.ACTIVE)
    archived = make_memory(
        content="Python archived preference",
        status=MemoryStatus.ARCHIVED,
    )

    vector_index.upsert(active)
    vector_index.upsert(archived)

    results = vector_index.search("Python development")

    returned_ids = {item["memory_id"] for item in results}

    assert str(active.memory_id) in returned_ids
    assert str(archived.memory_id) not in returned_ids


def test_search_can_include_inactive_memories(vector_index):
    archived = make_memory(
        content="Python archived preference",
        status=MemoryStatus.ARCHIVED,
    )

    vector_index.upsert(archived)

    results = vector_index.search(
        "Python development",
        include_inactive=True,
    )

    assert any(
        item["memory_id"] == str(archived.memory_id)
        for item in results
    )


def test_delete_removes_memory_from_search(vector_index):
    memory = make_memory()
    vector_index.upsert(memory)

    vector_index.delete(str(memory.memory_id))

    results = vector_index.search("Python development")

    assert all(
        item["memory_id"] != str(memory.memory_id)
        for item in results
    )


@pytest.mark.parametrize(
    ("query", "limit", "message"),
    [
        (" ", 5, "empty"),
        ("Python", 0, "limit"),
    ],
)
def test_search_rejects_invalid_arguments(
    vector_index,
    query,
    limit,
    message,
):
    with pytest.raises(ValueError, match=message):
        vector_index.search(query, limit=limit)


def test_search_respects_result_limit(vector_index):
    for _ in range(3):
        vector_index.upsert(make_memory())

    results = vector_index.search(
        "Python development",
        limit=2,
    )

    assert len(results) == 2