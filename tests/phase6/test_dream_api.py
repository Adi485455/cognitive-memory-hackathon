"""API coverage for automatic and explicitly triggered Dream passes."""

from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import (
    get_dream_orchestrator,
    get_evidence_registry,
    get_memory_service,
)
from memory_engine.dreaming import DreamOrchestrator, DreamQueue
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


class FakeGraphIndex:
    def upsert_memory_relationship(self, *args, **kwargs):
        self.relationship = (args, kwargs)


def test_dream_run_writes_shared_entity_relationship(tmp_path):
    root = tmp_path / "data"
    service = PersistentMemoryService(SQLiteMemoryRepository(root / "memories.sqlite3"))
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
    graph_index = FakeGraphIndex()
    dream = DreamOrchestrator(
        queue=DreamQueue(root / "dream_jobs.sqlite3"),
        memory_service=service,
        graph_index=graph_index,
    )
    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    app.dependency_overrides[get_dream_orchestrator] = lambda: dream

    try:
        with TestClient(app) as client:
            entity_id = "6e807246-57d7-48f0-8709-6818f65ace20"
            for content in ("Project Orion uses Python.", "Project Orion deploys weekly."):
                response = client.post(
                    "/v1/memories",
                    json={
                        "content": content,
                        "source": "test",
                        "scope": "project-orion",
                        "entity_ids": [entity_id],
                    },
                )
                assert response.status_code == 201, response.text

            # The second create request's background task has already run Dream.
            assert graph_index.relationship[1]["relation_type"] == "shares_entity"
            assert len(dream.queue.list_jobs()) == 2
            canonical_relations = service.repository.list_dream_relationships()
            assert len(canonical_relations) == 1
            assert canonical_relations[0]["evidence_ids"]
            assert canonical_relations[0]["relationship_id"] == graph_index.relationship[1]["relationship_id"]

            response = client.post("/v1/dreams/run")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "completed"
    assert result["discovered_relationships"] == 1
    assert result["relationships_written"] == 1
    assert graph_index.relationship[1]["relation_type"] == "shares_entity"
