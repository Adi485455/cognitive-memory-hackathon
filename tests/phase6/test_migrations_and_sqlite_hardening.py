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
