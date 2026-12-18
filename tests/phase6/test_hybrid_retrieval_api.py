"""End-to-end API tests for hybrid memory retrieval."""

from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import (
    get_evidence_registry,
    get_index_synchronizer,
    get_memory_service,
    get_vector_index,
)
from memory_engine.kernel.ids import MemoryId
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


class FakeVectorIndex:
    def __init__(self, candidates):
        self.candidates = candidates

    def search(self, query, *, scope, limit, score_threshold=None):
        assert query == "preferred tools"
        assert scope == "team-a"
        return self.candidates


class FakeGraphIndex:
    def __init__(self, neighbors):
        self.neighbors = neighbors

    def expand_from_memories(self, memory_ids, *, scope, limit):
        assert self.neighbors[0]["seed"] in memory_ids
        assert len(memory_ids) == 2
        assert scope == "team-a"
        return [{"memory_id": item["id"]} for item in self.neighbors[1:]]


class FakeSynchronizer:
    def __init__(self, graph_index):
        self.graph_index = graph_index


def test_retrieve_uses_vector_graph_sqlite_and_evidence(tmp_path):
    root = tmp_path / "data"
    service = PersistentMemoryService(
        SQLiteMemoryRepository(root / "memories.sqlite3")
    )
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))

    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    with TestClient(app) as client:
        created = []
        for content in (
            "The team prefers Python.",
            "The project uses FastAPI.",
            "Private memory from another scope.",
        ):
            response = client.post(
                "/v1/memories",
                json={"content": content, "source": "test-source", "scope": "team-a" if len(created) < 2 else "team-b"},
            )
            assert response.status_code == 201, response.text
            created.append(response.json())

        seed_id, graph_id, other_scope_id = [item["memory_id"] for item in created]
        service.archive(MemoryId(value=other_scope_id), expected_version=1)
        app.dependency_overrides[get_vector_index] = lambda: FakeVectorIndex([
            {"memory_id": seed_id, "score": 0.91},
            # Deliberately return a cross-scope candidate; SQLite must reject it.
            {"memory_id": other_scope_id, "score": 0.88},
        ])
        app.dependency_overrides[get_index_synchronizer] = lambda: FakeSynchronizer(
            FakeGraphIndex([{"seed": seed_id}, {"id": graph_id}, {"id": other_scope_id}])
        )

        try:
            response = client.post(
                "/v1/memories/retrieve",
                json={"query": "preferred tools", "scope": "team-a", "limit": 10},
            )
        finally:
            app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    assert {item["relation"] for item in body["items"]} == {"semantic", "graph"}
    assert all(item["memory"]["scope"] == "team-a" for item in body["items"])
    assert all(item["memory"]["status"] == "active" for item in body["items"])
    seed_result = next(item for item in body["items"] if item["memory"]["memory_id"] == seed_id)
    assert seed_result["evidence"][0]["source"] == "test-source"
    assert seed_result["evidence"][0]["content"] == "The team prefers Python."
    assert seed_result["evidence"][0]["content_hash"]
    assert seed_result["evidence_complete"] is True
    assert "The project uses FastAPI." in body["context"]
    assert "The team prefers Python." in body["context"]
    assert "Evidence " in body["context"]
