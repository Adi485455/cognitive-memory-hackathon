"""Tests for Idempotency-Key support across POST, PATCH, and DELETE writes."""

import pytest
from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import get_evidence_registry, get_memory_service
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


@pytest.fixture
def idem_client(tmp_path):
    root = tmp_path / "idem"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    service = PersistentMemoryService(repo)
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"), sqlite_repository=repo)
    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    try:
        with TestClient(app) as client:
            yield client, service
    finally:
        app.dependency_overrides.clear()


def test_idempotency_replay_and_payload_mismatch(idem_client):
    client, service = idem_client
    payload = {"content": "Idempotent memory A", "source": "test", "scope": "user"}

    r1 = client.post("/v1/memories", json=payload, headers={"Idempotency-Key": "k-1"})
    assert r1.status_code == 201
    assert "Idempotency-Replayed" not in r1.headers
    mid = r1.json()["memory_id"]

    # Replay with exact same key and payload -> same memory_id, no second mutation
    r2 = client.post("/v1/memories", json=payload, headers={"Idempotency-Key": "k-1"})
    assert r2.status_code == 201
    assert r2.headers.get("Idempotency-Replayed") == "true"
    assert r2.json()["memory_id"] == mid
    assert len(service.list_memories()) == 1

    # Reuse same key with different payload -> 422
    r3 = client.post(
        "/v1/memories",
        json={"content": "Different memory B", "source": "test", "scope": "user"},
        headers={"Idempotency-Key": "k-1"},
    )
    assert r3.status_code == 422

    # PATCH idempotency
    p1 = client.patch(
        f"/v1/memories/{mid}",
        json={"expected_version": 1, "content": "Updated A"},
        headers={"Idempotency-Key": "patch-1"},
    )
    assert p1.status_code == 200
    p2 = client.patch(
        f"/v1/memories/{mid}",
        json={"expected_version": 1, "content": "Updated A"},
        headers={"Idempotency-Key": "patch-1"},
    )
    assert p2.status_code == 200
    assert p2.headers.get("Idempotency-Replayed") == "true"
    assert p2.json()["version"] == 2

    # DELETE idempotency
    d1 = client.delete(f"/v1/memories/{mid}", headers={"Idempotency-Key": "del-1"})
    assert d1.status_code == 200
    d2 = client.delete(f"/v1/memories/{mid}", headers={"Idempotency-Key": "del-1"})
    assert d2.status_code == 200
    assert d2.headers.get("Idempotency-Replayed") == "true"
    assert d2.json()["status"] == "archived"
