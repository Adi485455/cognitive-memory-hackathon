# ADR-0001: SQLite Synchronous Mode and Versioned Schema Migrations

## Status
Accepted (Phase 1)

## Context
The Cognitive Memory Engine uses SQLite as its single canonical source of truth. Under concurrent multi-thread/multi-process access and crash scenarios, we must balance durability, write latency, and safe schema evolution.

## Decisions
1. **WAL + `synchronous=NORMAL` (configurable via `MEMORY_SQLITE_SYNCHRONOUS=NORMAL|FULL`):**
   - `WAL` mode allows concurrent readers alongside a single writer with `busy_timeout=5000` ms (`MEMORY_SQLITE_BUSY_TIMEOUT_MS`).
   - `synchronous=NORMAL` in WAL mode fsyncs on checkpoint/WAL sync and is safe against application crashes while avoiding per-commit fsync bottlenecks; operators requiring strict power-loss fsync durability can set `MEMORY_SQLITE_SYNCHRONOUS=FULL`.
2. **Startup `PRAGMA integrity_check` (`MEMORY_SQLITE_INTEGRITY_CHECK=true`):**
   - Verifies database integrity on open for file-backed DBs.
3. **Versioned SQL Migrations (`schema_migrations` table):**
   - Ordered migrations run inside transactions on startup.
   - If the database contains a migration version newer than `LATEST_SCHEMA_VERSION`, startup fails fast with a `RuntimeError` to prevent silent data corruption from code/schema skew.
