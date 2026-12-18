"""Opt-in live integration tests for Gemini, Groq, and TypeSafe providers.

Run manually with:
    RUN_LIVE_TESTS=1 .venv/bin/python -m pytest tests/phase6/test_live_providers.py -v
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import (
    get_evidence_registry,
    get_index_synchronizer,
    get_memory_orchestrator,
    get_memory_service,
    get_vector_index,
)
from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.decision import GeminiJEVAdapter, TypeSafeJEVAdapter
from memory_engine.formation.candidate import CandidateBuilder
from memory_engine.formation.ingestion import ExperienceIngestor
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


def _load_dotenv_if_present() -> None:
    env_file = Path(".env")
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS", "0") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live network tests against Gemini, Groq, and TypeSafe.",
)


def test_live_gemini_and_groq_chat(tmp_path, monkeypatch):
    _load_dotenv_if_present()
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("GROQ_API_KEY"):
        pytest.skip("GEMINI_API_KEY and GROQ_API_KEY must be set in env/.env")

    root = tmp_path / "live_chat"
    service = PersistentMemoryService(SQLiteMemoryRepository(root / "memories.sqlite3"))
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
    orchestrator = MemoryOrchestrator(service, evidence)

    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    app.dependency_overrides[get_memory_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_index_synchronizer] = lambda: None
    app.dependency_overrides[get_vector_index] = lambda: None

    try:
        with TestClient(app) as client:
            monkeypatch.setenv("MEMORY_CHAT_PROVIDER", "gemini")
            r1 = client.post(
                "/v1/chat",
                json={"message": "Project Atlas uses FalkorDB and Qdrant.", "scope": "live"},
            )
            assert r1.status_code == 200, r1.text
            assert r1.json()["provider"] == "gemini"
            assert r1.json()["ingestion_status"] == "stored"

            r2 = client.post(
                "/v1/chat",
                json={"message": "Which databases does Project Atlas use? Answer briefly.", "scope": "live"},
            )
            assert r2.status_code == 200, r2.text
            assert len(r2.json()["used_memories"]) >= 1
            assert "falkordb" in r2.json()["answer"].lower() or "qdrant" in r2.json()["answer"].lower()

            monkeypatch.setenv("MEMORY_CHAT_PROVIDER", "groq")
            r3 = client.post(
                "/v1/chat",
                json={"message": "Which graph database does Project Atlas use? Answer briefly.", "scope": "live"},
            )
            assert r3.status_code == 200, r3.text
            assert r3.json()["provider"] == "groq"
            assert len(r3.json()["used_memories"]) >= 1
            assert "falkordb" in r3.json()["answer"].lower()
    finally:
        app.dependency_overrides.clear()


def test_live_gemini_and_typesafe_jev():
    _load_dotenv_if_present()
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("TYPESAFE_API_KEY"):
        pytest.skip("GEMINI_API_KEY and TYPESAFE_API_KEY must be set in env/.env")

    cand = CandidateBuilder().build(
        ExperienceIngestor().ingest("The user prefers Python and FastAPI for backend services.")
    )

    gem_dec = GeminiJEVAdapter().evaluate(cand, ())
    assert gem_dec.metadata.get("provider") == "gemini"
    assert gem_dec.action.value == "store"

    ts_dec = TypeSafeJEVAdapter().evaluate(cand, ())
    assert ts_dec.metadata.get("provider") == "typesafe"
    assert ts_dec.action.value in {"store", "uncertain", "escalate"}
