"""Tests for optional X-API-Key authentication and in-memory rate limiting."""

import pytest
from fastapi.testclient import TestClient

from memory_engine.api.app import app
from memory_engine.api.dependencies import get_evidence_registry, get_memory_service
from memory_engine.api.middleware import get_rate_limiter
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


@pytest.fixture
def client(tmp_path):
    get_rate_limiter().reset()
    root = tmp_path / "auth_test"
    service = PersistentMemoryService(SQLiteMemoryRepository(root / "memories.sqlite3"))
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence
    try:
        with TestClient(app) as tc:
            yield tc
    finally:
        app.dependency_overrides.clear()
        get_rate_limiter().reset()


def test_auth_disabled_allows_requests(client, monkeypatch):
    monkeypatch.delenv("MEMORY_API_KEYS", raising=False)
    res = client.get("/v1/memories")
    assert res.status_code == 200


def test_auth_enabled_keeps_public_routes_open(client, monkeypatch):
    monkeypatch.setenv("MEMORY_API_KEYS", "secret-alpha,secret-beta")
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200


def test_auth_enabled_rejects_missing_or_invalid_key(client, monkeypatch):
    monkeypatch.setenv("MEMORY_API_KEYS", "secret-alpha,secret-beta")
    assert client.get("/v1/memories").status_code == 401
    assert client.get("/v1/memories", headers={"X-API-Key": "wrong-key"}).status_code == 401


def test_auth_enabled_accepts_valid_key(client, monkeypatch):
    monkeypatch.setenv("MEMORY_API_KEYS", "secret-alpha,secret-beta")
    assert client.get("/v1/memories", headers={"X-API-Key": "secret-beta"}).status_code == 200


def test_rate_limit_per_ip_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.delenv("MEMORY_API_KEYS", raising=False)
    monkeypatch.setenv("MEMORY_RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("MEMORY_RATE_LIMIT_WINDOW_SECONDS", "60")

    assert client.get("/v1/memories").status_code == 200
    assert client.get("/v1/memories").status_code == 200
    blocked = client.get("/v1/memories")
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    # Public routes remain accessible
    assert client.get("/health").status_code == 200


def test_rate_limit_isolated_per_api_key(client, monkeypatch):
    monkeypatch.setenv("MEMORY_API_KEYS", "key-one,key-two")
    monkeypatch.setenv("MEMORY_RATE_LIMIT_REQUESTS", "1")
    monkeypatch.setenv("MEMORY_RATE_LIMIT_WINDOW_SECONDS", "60")

    assert client.get("/v1/memories", headers={"X-API-Key": "key-one"}).status_code == 200
    blocked = client.get("/v1/memories", headers={"X-API-Key": "key-one"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Different API key has its own quota
    assert client.get("/v1/memories", headers={"X-API-Key": "key-two"}).status_code == 200


def test_docs_protected_and_studio_ui_supports_api_key(client, monkeypatch):
    monkeypatch.setenv("MEMORY_API_KEYS", "secret-alpha")
    ui = client.get("/")
    assert ui.status_code == 200
    assert "api-key-input" in ui.text
    assert "X-API-Key" in ui.text

    assert client.get("/docs").status_code == 401
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/openapi.json", headers={"X-API-Key": "secret-alpha"}).status_code == 200


def test_rate_limit_respects_x_forwarded_for(client, monkeypatch):
    monkeypatch.delenv("MEMORY_API_KEYS", raising=False)
    monkeypatch.setenv("MEMORY_RATE_LIMIT_REQUESTS", "1")
    monkeypatch.setenv("MEMORY_RATE_LIMIT_WINDOW_SECONDS", "60")

    assert client.get("/v1/memories", headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 200
    assert client.get("/v1/memories", headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 429
    assert client.get("/v1/memories", headers={"X-Forwarded-For": "203.0.113.11"}).status_code == 200
