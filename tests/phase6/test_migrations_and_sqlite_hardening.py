"""Tests for SQLite schema migrations, startup integrity checks, and durability pragmas."""

import json
import sqlite3
from datetime import datetime, timezone

import pytest

from memory_engine.kernel.ids import EvidenceId, MemoryId
from memory_engine.storage.migrations import LATEST_SCHEMA_VERSION
from memory_engine.storage.sqlite_memory_repository import SQLiteMemoryRepository


def test_migrates_legacy_v0_schema_preserving_real_data(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"
    mid = str(MemoryId.new())
    ev_id = str(EvidenceId.new())
    now = datetime.now(timezone.utc).isoformat()
    legacy_record = json.dumps({
        "content": "Legacy memory about Project Orion.",
        "memory_type": "semantic",
        "evidence_ids": [ev_id],
        "created_at": now,
        "updated_at": now,
        "learned_at": now,
        "status": "active",
        "version": 1,
        "importance": 0.7,
        "confidence": 0.8,
        "scope": "legacy-scope",
        "entity_ids": [],
        "supersedes": [],
        "metadata": {},
    })

    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE memories (memory_id TEXT PRIMARY KEY, version INTEGER NOT NULL, record_json TEXT NOT NULL)")
    conn.execute("CREATE TABLE domain_events (event_id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, memory_version INTEGER NOT NULL, occurred_at TEXT NOT NULL, record_json TEXT NOT NULL)")
    conn.execute("CREATE TABLE dream_relationships (relationship_id TEXT PRIMARY KEY, source_memory_id TEXT NOT NULL, target_memory_id TEXT NOT NULL, relation_type TEXT NOT NULL, confidence REAL NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL, evidence_ids_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE index_sync_jobs (memory_id TEXT PRIMARY KEY, requested_version INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, updated_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE entities (entity_id TEXT PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL, entity_type TEXT NOT NULL, record_json TEXT NOT NULL)")
    conn.execute("INSERT INTO memories VALUES (?, 1, ?)", (mid, legacy_record))
    conn.commit()
    conn.close()

    repo = SQLiteMemoryRepository(db_path)
    got = repo.get(MemoryId(value=mid))
    assert got.content == "Legacy memory about Project Orion."
    assert got.scope == "legacy-scope"

    with sqlite3.connect(db_path) as check:
        ver = check.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        assert ver == LATEST_SCHEMA_VERSION
        row = check.execute("SELECT scope, status, normalized_hash FROM memories WHERE memory_id = ?", (mid,)).fetchone()
        assert row[0] == "legacy-scope"
        assert row[1] == "active"
        assert len(row[2]) == 64


def test_refuses_to_start_against_newer_schema(tmp_path):
    db_path = tmp_path / "future.sqlite3"
    SQLiteMemoryRepository(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
            (LATEST_SCHEMA_VERSION + 5, "future_migration", datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()

    with pytest.raises(RuntimeError, match="newer than supported version"):
        SQLiteMemoryRepository(db_path)


def test_invalid_sqlite_synchronous_mode_fails_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_SQLITE_SYNCHRONOUS", "OFF")
    with pytest.raises(ValueError, match="Invalid MEMORY_SQLITE_SYNCHRONOUS"):
        SQLiteMemoryRepository(tmp_path / "bad_pragma.sqlite3")


def test_sqlite_synchronous_defaults_to_full_and_normal_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMORY_SQLITE_SYNCHRONOUS", raising=False)
    repo_full = SQLiteMemoryRepository(tmp_path / "full.sqlite3")
    with repo_full._connect() as conn:
        # SQLite PRAGMA synchronous: 2 == FULL, 1 == NORMAL
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2

    monkeypatch.setenv("MEMORY_SQLITE_SYNCHRONOUS", "NORMAL")
    repo_norm = SQLiteMemoryRepository(tmp_path / "norm.sqlite3")
    with repo_norm._connect() as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1


def test_v2_migration_archives_older_active_duplicates_deterministically_and_logs(tmp_path, caplog):
    import logging

    db_path = tmp_path / "legacy_dups.sqlite3"
    older_id = str(MemoryId.new())
    newer_id = str(MemoryId.new())
    ev_id = str(EvidenceId.new())
    t_old = "2025-01-01T00:00:00+00:00"
    t_new = "2025-06-01T00:00:00+00:00"

    def make_rec(ts: str, text: str) -> str:
        return json.dumps({
            "content": text,
            "memory_type": "semantic",
            "evidence_ids": [ev_id],
            "created_at": ts,
            "updated_at": ts,
            "learned_at": ts,
            "status": "active",
            "version": 1,
            "importance": 0.5,
            "confidence": 0.8,
            "scope": "dup-scope",
            "entity_ids": [],
            "supersedes": [],
            "metadata": {},
        })

    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE memories (memory_id TEXT PRIMARY KEY, version INTEGER NOT NULL, record_json TEXT NOT NULL)")
    conn.execute("CREATE TABLE domain_events (event_id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, memory_version INTEGER NOT NULL, occurred_at TEXT NOT NULL, record_json TEXT NOT NULL)")
    conn.execute("CREATE TABLE dream_relationships (relationship_id TEXT PRIMARY KEY, source_memory_id TEXT NOT NULL, target_memory_id TEXT NOT NULL, relation_type TEXT NOT NULL, confidence REAL NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL, evidence_ids_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE index_sync_jobs (memory_id TEXT PRIMARY KEY, requested_version INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, updated_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE entities (entity_id TEXT PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL, entity_type TEXT NOT NULL, record_json TEXT NOT NULL)")
    conn.execute("INSERT INTO memories VALUES (?, 1, ?)", (older_id, make_rec(t_old, "User prefers Python.")))
    conn.execute("INSERT INTO memories VALUES (?, 1, ?)", (newer_id, make_rec(t_new, "  user   prefers python. ")))
    conn.commit()
    conn.close()

    with caplog.at_level(logging.WARNING):
        repo = SQLiteMemoryRepository(db_path)

    assert repo.get(MemoryId(value=newer_id)).status.value == "active"
    older = repo.get(MemoryId(value=older_id))
    assert older.status.value == "archived"
    assert older.version == 2
    assert any(e.event_type.value == "memory.archived" for e in repo.list_events_for_memory(MemoryId(value=older_id)))
    assert older_id in caplog.text


def test_patch_update_recomputes_hash_and_returns_409_on_active_collision(tmp_path):
    from fastapi.testclient import TestClient
    from memory_engine.api.app import app
    from memory_engine.api.dependencies import get_evidence_registry, get_memory_service
    from memory_engine.storage import EvidenceRegistry, ObjectStore, PersistentMemoryService

    root = tmp_path / "patch_409"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    service = PersistentMemoryService(repo)
    evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"), sqlite_repository=repo)
    app.dependency_overrides[get_memory_service] = lambda: service
    app.dependency_overrides[get_evidence_registry] = lambda: evidence

    try:
        with TestClient(app) as client:
            r1 = client.post("/v1/memories", json={"content": "Fact Alpha", "source": "test", "scope": "s1"})
            r2 = client.post("/v1/memories", json={"content": "Fact Beta", "source": "test", "scope": "s1"})
            assert r1.status_code == 201 and r2.status_code == 201
            m2 = r2.json()["memory_id"]

            # Colliding update -> 409 Conflict
            conflict = client.patch(f"/v1/memories/{m2}", json={"expected_version": 1, "content": "  fact alpha "})
            assert conflict.status_code == 409

            # Non-colliding update -> 200 and updates normalized_hash
            ok = client.patch(f"/v1/memories/{m2}", json={"expected_version": 1, "content": "Fact Gamma"})
            assert ok.status_code == 200
            with sqlite3.connect(root / "memories.sqlite3") as conn:
                h = conn.execute("SELECT normalized_hash FROM memories WHERE memory_id = ?", (m2,)).fetchone()[0]
                from memory_engine.storage.migrations import normalize_content_hash
                assert h == normalize_content_hash("Fact Gamma")
    finally:
        app.dependency_overrides.clear()
