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


def test_idempotency_scoped_by_api_key_no_cross_key_leak(idem_client, monkeypatch):
    client, service = idem_client
    monkeypatch.setenv("MEMORY_API_KEYS", "tenant-a-key,tenant-b-key")
    payload = {"content": "Tenant A secret fact", "source": "test", "scope": "user"}

    r_a = client.post(
        "/v1/memories",
        json=payload,
        headers={"X-API-Key": "tenant-a-key", "Idempotency-Key": "shared-k"},
    )
    assert r_a.status_code == 201

    # Different API key using same Idempotency-Key + same path must NOT replay tenant A's response
    r_b = client.post(
        "/v1/memories",
        json={"content": "Tenant B own fact", "source": "test", "scope": "user"},
        headers={"X-API-Key": "tenant-b-key", "Idempotency-Key": "shared-k"},
    )
    assert r_b.status_code == 201
    assert "Idempotency-Replayed" not in r_b.headers
    assert r_b.json()["memory_id"] != r_a.json()["memory_id"]


def test_idempotency_in_progress_returns_409_and_5xx_or_oversized_not_cached(idem_client, monkeypatch):
    client, service = idem_client
    repo = service.repository

    # Simulate an in-progress request holding the key
    import hashlib, json
    payload = {"content": "In progress test", "source": "test", "scope": "user"}
    req_hash = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    repo.claim_idempotency_key("anonymous", "busy-k", "POST", "/v1/memories", request_hash=req_hash, ttl_seconds=60)
    r_busy = client.post("/v1/memories", json=payload, headers={"Idempotency-Key": "busy-k"})
    assert r_busy.status_code == 409

    # 5xx responses must NOT be cached (e.g. /v1/chat without GEMINI_API_KEY -> 503)
    monkeypatch.setenv("MEMORY_CHAT_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r_503 = client.post("/v1/chat", json={"message": "hi"}, headers={"Idempotency-Key": "err-k"})
    assert r_503.status_code == 503
    assert repo.claim_idempotency_key("anonymous", "err-k", "POST", "/v1/chat", request_hash="any", ttl_seconds=60)["state"] == "claimed"
    repo.release_idempotency_key("anonymous", "err-k", "POST", "/v1/chat")

    # Oversized response (> cap) must NOT be cached
    monkeypatch.setenv("MEMORY_IDEMPOTENCY_MAX_RESPONSE_BYTES", "64")
    r_big = client.post(
        "/v1/memories",
        json={"content": "Oversized response test content", "source": "test", "scope": "user"},
        headers={"Idempotency-Key": "big-k"},
    )
    assert r_big.status_code == 201
    assert repo.claim_idempotency_key("anonymous", "big-k", "POST", "/v1/memories", request_hash="any", ttl_seconds=60)["state"] == "claimed"
