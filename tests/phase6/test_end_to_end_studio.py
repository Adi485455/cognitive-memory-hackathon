"""End-to-end tests for conversation segmentation, entity/graph building, RRF retrieval, Dream consolidation, and Studio UI."""

from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import (
    get_dream_orchestrator,
    get_evidence_registry,
    get_index_synchronizer,
    get_memory_orchestrator,
    get_memory_service,
    get_vector_index,
)
from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.decision.gemini_adapter import GeminiJEVAdapter
from memory_engine.dreaming import DreamOrchestrator, DreamQueue
from memory_engine.formation.candidate import CandidateBuilder
from memory_engine.formation.ingestion import ExperienceIngestor
from memory_engine.kernel.models import MemoryType
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)
from memory_engine.storage.in_memory_graph import EmbeddedGraphIndex
from memory_engine.storage.index_sync import IndexSynchronizer


def test_six_memory_types_supported():
    assert len(list(MemoryType)) == 6
    assert MemoryType.REFLECTIVE.value == "reflective"


def test_gemini_adapter_falls_back_cleanly_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    adapter = GeminiJEVAdapter(api_key=None)
    event = ExperienceIngestor().ingest("I prefer Python for APIs.")
    candidate = CandidateBuilder().build(event)
    decision = adapter.evaluate(candidate, ())
    assert decision.action.value == "store"


def test_conversation_ingest_graph_stats_and_dream(tmp_path):
    root = tmp_path / "studio"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
    graph_index = EmbeddedGraphIndex()
    sync = IndexSynchronizer(
        canonical_source=repo,
        graph_index=graph_index,
        vector_index=None,
        job_repository=repo,
    )
    service = PersistentMemoryService(repo, index_synchronizer=sync)
    orchestrator = MemoryOrchestrator(service, evidence)
    dream = DreamOrchestrator(
        queue=DreamQueue(root / "dream_jobs.sqlite3"),
        memory_service=service,
        graph_index=graph_index,
        auto_consolidate_duplicates=True,
    )

    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    app.dependency_overrides[get_memory_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_index_synchronizer] = lambda: sync
    app.dependency_overrides[get_dream_orchestrator] = lambda: dream
    app.dependency_overrides[get_vector_index] = lambda: None

    try:
        with TestClient(app) as client:
            # 1. Serve dashboard HTML
            ui = client.get("/")
            assert ui.status_code == 200
            assert "Cognitive Memory Engine" in ui.text

            # 2. Ingest multi-turn conversation into episodes, memories, and entities
            conv = (
                "User: I prefer Python and FastAPI for backend services.\n"
                "Assistant: Great! What is Project Orion using?\n"
                "User: Currently Project Orion uses Qdrant and FalkorDB for graph memory.\n"
                "Assistant: Anything else?\n"
                "User: Always run pytest before deploying Project Orion with Docker."
            )
            ingest_res = client.post(
                "/v1/conversations/ingest",
                json={"conversation": conv, "scope": "studio"},
            )
            assert ingest_res.status_code == 200, ingest_res.text
            body = ingest_res.json()
            assert body["episode_count"] >= 2
            assert body["memories_created"] >= 2
            names = {e["name"] for e in body["entities_extracted"]}
            assert "Python" in names
            assert "Project Orion" in names

            # 3. Inspect full knowledge graph
            graph_res = client.get("/v1/memories/graph", params={"scope": "studio"})
            assert graph_res.status_code == 200
            g = graph_res.json()
            assert g["node_count"] >= 4
            assert g["edge_count"] >= 2

            # 4. Trigger Dream consolidation
            dream_res = client.post("/v1/dream", json={"auto_consolidate": True})
            assert dream_res.status_code == 200, dream_res.text
            assert dream_res.json()["status"] == "completed"

            # 5. Stats endpoint
            stats_res = client.get("/v1/memories/stats", params={"scope": "studio"})
            assert stats_res.status_code == 200
            stats = stats_res.json()
            assert stats["active_memories"] >= 2
            assert stats["total_entities"] >= 2
    finally:
        app.dependency_overrides.clear()


def test_conversation_ingest_preserves_temporal_bounds_and_schedules_dream(tmp_path):
    root = tmp_path / "temporal_dream"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
    graph_index = EmbeddedGraphIndex()
    sync = IndexSynchronizer(
        canonical_source=repo,
        graph_index=graph_index,
        vector_index=None,
        job_repository=repo,
    )
    service = PersistentMemoryService(repo, index_synchronizer=sync)
    orchestrator = MemoryOrchestrator(service, evidence)
    dream = DreamOrchestrator(
        queue=DreamQueue(root / "dream_jobs.sqlite3"),
        memory_service=service,
        graph_index=graph_index,
    )

    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    app.dependency_overrides[get_memory_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_index_synchronizer] = lambda: sync
    app.dependency_overrides[get_dream_orchestrator] = lambda: dream
    app.dependency_overrides[get_vector_index] = lambda: None

    try:
        with TestClient(app) as client:
            conv = (
                "User: Starting today I use Qdrant for Project Orion until next week only.\n"
                "Assistant: Noted.\n"
                "User: Project Orion also depends on Qdrant for hybrid search."
            )
            res = client.post(
                "/v1/conversations/ingest",
                json={"conversation": conv, "scope": "temporal-test"},
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["memories_created"] == 2

            memories = [m for m in service.list_memories() if m.scope == "temporal-test"]
            assert len(memories) == 2
            assert any(m.valid_from is not None and m.valid_until is not None for m in memories)

            # BackgroundTasks runs after response in TestClient, so Dream discovery
            # should have persisted the shared-entity relationship automatically.
            rels = repo.list_dream_relationships()
            assert len(rels) >= 1
    finally:
        app.dependency_overrides.clear()
