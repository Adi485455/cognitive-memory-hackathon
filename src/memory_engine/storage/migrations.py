"""Versioned SQLite schema migrations and durability pragmas."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

logger = logging.getLogger(__name__)

LATEST_SCHEMA_VERSION = 3


def normalize_content_hash(content: str) -> str:
    """Compute canonical normalized SHA-256 hash for active-memory deduplication."""
    normalized = " ".join(content.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def configured_synchronous_mode() -> str:
    mode = os.getenv("MEMORY_SQLITE_SYNCHRONOUS", "NORMAL").strip().upper()
    if mode not in {"NORMAL", "FULL"}:
        raise ValueError(
            f"Invalid MEMORY_SQLITE_SYNCHRONOUS={mode!r}. Expected 'NORMAL' or 'FULL'."
        )
    return mode


def configured_busy_timeout_ms() -> int:
    raw = os.getenv("MEMORY_SQLITE_BUSY_TIMEOUT_MS", "5000").strip()
    value = int(raw)
    if value < 0:
        raise ValueError("MEMORY_SQLITE_BUSY_TIMEOUT_MS must be non-negative.")
    return value


def configured_integrity_check() -> bool:
    return os.getenv("MEMORY_SQLITE_INTEGRITY_CHECK", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }


def apply_sqlite_pragmas(connection: sqlite3.Connection) -> None:
    """Apply durability and concurrency pragmas to a SQLite connection."""
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(f"PRAGMA busy_timeout = {configured_busy_timeout_ms()}")
    connection.execute(f"PRAGMA synchronous = {configured_synchronous_mode()}")


def run_migrations(connection: sqlite3.Connection, *, check_integrity: bool = False) -> int:
    """Apply pending schema migrations and fail fast on newer schemas."""
    connection.execute("PRAGMA journal_mode = WAL")
    apply_sqlite_pragmas(connection)

    if check_integrity and configured_integrity_check():
        row = connection.execute("PRAGMA integrity_check").fetchone()
        status = row[0] if row else "unknown"
        if status != "ok":
            raise RuntimeError(f"SQLite integrity_check failed: {status}")

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )

    row = connection.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    current_version = int(row[0]) if row else 0

    if current_version > LATEST_SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema version {current_version} is newer than "
            f"supported version {LATEST_SCHEMA_VERSION}; refusing to start."
        )

    if current_version < 1:
        _apply_v1(connection)
        _record_migration(connection, 1, "initial_canonical_schema")

    if current_version < 2:
        _apply_v2(connection)
        _record_migration(connection, 2, "atomic_evidence_dedup_idempotency_and_indexes")

    if current_version < 3:
        _apply_v3(connection)
        _record_migration(connection, 3, "scoped_in_progress_idempotency")

    return LATEST_SCHEMA_VERSION


def _record_migration(connection: sqlite3.Connection, version: int, name: str) -> None:
    connection.execute(
        "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
        (version, name, datetime.now(timezone.utc).isoformat()),
    )
    connection.commit()


def _apply_v1(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            memory_id TEXT PRIMARY KEY,
            version INTEGER NOT NULL,
            record_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS domain_events (
            event_id TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL,
            memory_version INTEGER NOT NULL,
            occurred_at TEXT NOT NULL,
            record_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_events_memory
        ON domain_events(memory_id, occurred_at)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS dream_relationships (
            relationship_id TEXT PRIMARY KEY,
            source_memory_id TEXT NOT NULL,
            target_memory_id TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            reason TEXT NOT NULL,
            evidence_ids_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(source_memory_id) REFERENCES memories(memory_id),
            FOREIGN KEY(target_memory_id) REFERENCES memories(memory_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS index_sync_jobs (
            memory_id TEXT PRIMARY KEY,
            requested_version INTEGER NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS entities (
            entity_id TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            name TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            record_json TEXT NOT NULL
        )
        """
    )
    connection.commit()


def _column_names(connection: sqlite3.Connection, table: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _apply_v2(connection: sqlite3.Connection) -> None:
    # 1. Add indexed columns to memories & backfill from existing record_json
    mem_cols = _column_names(connection, "memories")
    if "scope" not in mem_cols:
        connection.execute("ALTER TABLE memories ADD COLUMN scope TEXT NOT NULL DEFAULT 'user'")
    if "status" not in mem_cols:
        connection.execute("ALTER TABLE memories ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
    if "normalized_hash" not in mem_cols:
        connection.execute("ALTER TABLE memories ADD COLUMN normalized_hash TEXT")

    rows = connection.execute("SELECT memory_id, record_json FROM memories").fetchall()
    active_groups: dict[tuple[str, str], list[tuple[str, str, dict]]] = {}
    for row in rows:
        mid = row[0]
        data = json.loads(row[1])
        scope = data.get("scope", "user")
        status = data.get("status", "active")
        norm_hash = normalize_content_hash(data.get("content", ""))
        connection.execute(
            "UPDATE memories SET scope = ?, status = ?, normalized_hash = ? WHERE memory_id = ?",
            (scope, status, norm_hash, mid),
        )
        if status == "active":
            active_groups.setdefault((scope, norm_hash), []).append(
                (str(data.get("created_at", "")), mid, data)
            )

    # Deterministically keep the newest active memory per (scope, normalized_hash)
    # and archive older duplicates while recording an audit event.
    now_iso = datetime.now(timezone.utc).isoformat()
    for (scope, norm_hash), group in active_groups.items():
        if len(group) <= 1:
            continue
        group.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, dup_mid, data in group[1:]:
            new_ver = int(data.get("version", 1)) + 1
            data["status"] = "archived"
            data["version"] = new_ver
            data["updated_at"] = now_iso
            connection.execute(
                "UPDATE memories SET version = ?, status = 'archived', record_json = ? WHERE memory_id = ?",
                (new_ver, json.dumps(data, ensure_ascii=False, sort_keys=True), dup_mid),
            )
            ev_id = str(uuid4())
            ev_json = json.dumps(
                {
                    "event_id": ev_id,
                    "event_type": "memory.archived",
                    "memory_id": dup_mid,
                    "memory_version": new_ver,
                    "occurred_at": now_iso,
                    "operation_id": "migration_v2_dedup",
                    "metadata": {"reason": "duplicate_active_memory_archived_by_migration"},
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            connection.execute(
                "INSERT INTO domain_events(event_id, memory_id, memory_version, occurred_at, record_json) VALUES (?, ?, ?, ?, ?)",
                (ev_id, dup_mid, new_ver, now_iso, ev_json),
            )
            logger.warning(
                "Migration v2 archived duplicate active memory: memory_id=%s scope=%s hash=%s",
                dup_mid,
                scope,
                norm_hash,
            )

    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_scope_status ON memories(scope, status)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_id_version ON memories(memory_id, version)"
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_active_dedup
        ON memories(scope, normalized_hash)
        WHERE status = 'active' AND normalized_hash IS NOT NULL
        """
    )

    # 2. Evidence metadata table (for atomic memory + evidence persistence)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS evidence_records (
            evidence_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            source_uri TEXT,
            source_span TEXT,
            metadata_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_evidence_content_hash ON evidence_records(content_hash)"
    )

    # 3. Idempotency keys table
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS idempotency_keys (
            idempotency_key TEXT NOT NULL,
            method TEXT NOT NULL,
            path TEXT NOT NULL,
            request_hash TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            response_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (idempotency_key, method, path)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_idempotency_expires ON idempotency_keys(expires_at)"
    )

    # 4. Dead-letter status on index_sync_jobs
    sync_cols = _column_names(connection, "index_sync_jobs")
    if "status" not in sync_cols:
        connection.execute(
            "ALTER TABLE index_sync_jobs ADD COLUMN status TEXT NOT NULL DEFAULT 'pending'"
        )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_index_sync_status ON index_sync_jobs(status, updated_at)"
    )
    connection.commit()


def _apply_v3(connection: sqlite3.Connection) -> None:
    """Rebuild idempotency_keys with principal_id scoping and in_progress state."""
    connection.execute("DROP TABLE IF EXISTS idempotency_keys")
    connection.execute(
        """
        CREATE TABLE idempotency_keys (
            principal_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            method TEXT NOT NULL,
            path TEXT NOT NULL,
            request_hash TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'in_progress',
            status_code INTEGER NOT NULL DEFAULT 0,
            response_json TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (principal_id, method, path, idempotency_key)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_idempotency_expires ON idempotency_keys(expires_at)"
    )
    connection.commit()
