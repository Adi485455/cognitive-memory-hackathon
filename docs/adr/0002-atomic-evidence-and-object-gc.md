# ADR-0002: Atomic Evidence Metadata in SQLite and ObjectStore GC

## Status
Accepted (Phase 1)

## Context
Previously, `EvidenceRegistry` wrote `evidence.json` and `ObjectStore` blobs before `SQLiteMemoryRepository` committed the memory row. A failure or crash during the SQLite commit left orphaned metadata in `evidence.json` and orphaned blobs on disk.

## Decision
1. **Write-first content-addressed bytes:** `ObjectStore.put(bytes)` writes immutable SHA-256 blobs first.
2. **Single SQLite transaction:** Evidence metadata (`evidence_records`), `memories`, `domain_events`, and `index_sync_jobs` are committed in **one** SQLite `BEGIN IMMEDIATE` transaction.
3. **Garbage collection:** If a SQLite transaction rolls back, `evidence_records` has no orphan row. The resulting unreferenced blob in `ObjectStore` is harmless and periodically removed by `ObjectStore.sweep_orphans(referenced_hashes, min_age_seconds=...)`.
