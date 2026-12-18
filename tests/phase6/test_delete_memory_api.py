"""Tests for soft-delete DELETE /v1/memories/{memory_id} endpoint."""

from uuid import uuid4

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import (
    get_evidence_registry,
    get_index_synchronizer,
    get_memory_service,
    get_vector_index,
)
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)
from memory_engine.storage.embeddings import DEFAULT_EMBEDDING_DIMENSION
from memory_engine.storage.in_memory_graph import EmbeddedGraphIndex
from memory_engine.storage.index_sync import IndexSynchronizer
from memory_engine.storage.vector_index import VectorIndex


class FakeEmbedding:
    def embed(self, text: str) -> list[float]:
        vec = [0.0] * DEFAULT_EMBEDDING_DIMENSION
        vec[0] = 1.0
        return vec


def test_soft_delete_archives_preserves_history_and_drops_from_indexes(tmp_path):
    root = tmp_path / "delete_test"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
    qdrant = QdrantClient(":memory:")
    vector_index = VectorIndex(
        client=qdrant,
        embedding_service=FakeEmbedding(),
        collection_name=f"del_{uuid4().hex}",
    )
    graph_index = EmbeddedGraphIndex()
    sync = IndexSynchronizer(
        canonical_source=repo,
        graph_index=graph_index,
        vector_index=vector_index,
        job_repository=repo,
    )
    service = PersistentMemoryService(repo, index_synchronizer=sync)

    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    app.dependency_overrides[get_index_synchronizer] = lambda: sync
    app.dependency_overrides[get_vector_index] = lambda: vector_index

    try:
        with TestClient(app) as client:
            created = client.post(
                "/v1/memories",
                json={"content": "Temporary staging note for Project Atlas.", "source": "test", "scope": "user"},
            )
            assert created.status_code == 201
            mid = created.json()["memory_id"]

            # Confirm present in retrieval before delete
            before = client.post(
                "/v1/memories/retrieve",
                json={"query": "Project Atlas", "scope": "user", "limit": 5},
            )
            assert before.status_code == 200
            assert before.json()["count"] == 1

            # Stale expected_version -> 409
            stale = client.delete(f"/v1/memories/{mid}", params={"expected_version": 99})
            assert stale.status_code == 409

            # Valid soft delete -> 200
            deleted = client.delete(f"/v1/memories/{mid}", params={"expected_version": 1})
            assert deleted.status_code == 200
            body = deleted.json()
            assert body["status"] == "archived"
            assert body["version"] == 2

            # Already archived -> 409
            again = client.delete(f"/v1/memories/{mid}")
            assert again.status_code == 409

            # History preserved
            hist = client.get(f"/v1/memories/{mid}/history")
            assert hist.status_code == 200
            event_types = [e["event_type"] for e in hist.json()["items"]]
            assert event_types == ["memory.created", "memory.archived"]

            # Dropped from vector search and hybrid retrieval
            assert vector_index.search("Project Atlas", scope="user") == []
            after = client.post(
                "/v1/memories/retrieve",
                json={"query": "Project Atlas", "scope": "user", "limit": 5},
            )
            assert after.status_code == 200
            assert after.json()["count"] == 0

            # Invalid ID -> 400; unknown ID -> 404
            assert client.delete("/v1/memories/not-a-uuid").status_code == 400
            assert client.delete(f"/v1/memories/{uuid4()}").status_code == 404
    finally:
        app.dependency_overrides.clear()
        qdrant.close()
