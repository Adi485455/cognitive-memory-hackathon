"""Transactional SQLite storage for canonical memories and domain events."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from memory_engine.kernel.events import (
    MemoryDomainEvent,
    MemoryEventType,
)
from memory_engine.kernel.ids import (
    EntityId,
    EventId,
    EvidenceId,
    MemoryId,
)
from memory_engine.kernel.models import (
    Entity,
    Evidence,
    Memory,
    MemoryStatus,
    MemoryType,
)
from memory_engine.storage.canonical_repository import (
    DuplicateMemoryError,
    MemoryVersionConflictError,
)
from memory_engine.storage.migrations import (
    apply_sqlite_pragmas,
    normalize_content_hash,
    run_migrations,
)


class SQLiteMemoryRepository:
    """Persist canonical memories and events transactionally."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        self._lock = RLock()

        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        with self._connect() as connection:
            run_migrations(
                connection,
                check_integrity=(self.database_path != ":memory:"),
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=10.0,
        )
        connection.row_factory = sqlite3.Row
        apply_sqlite_pragmas(connection)
        return connection

    @staticmethod
    def _serialize_memory(memory: Memory) -> str:
        data = {
            "content": memory.content,
            "memory_type": memory.memory_type.value,
            "evidence_ids": [
                str(item) for item in memory.evidence_ids
            ],
            "created_at": memory.created_at.isoformat(),
            "updated_at": memory.updated_at.isoformat(),
            "learned_at": memory.learned_at.isoformat(),
            "valid_from": (
                memory.valid_from.isoformat()
                if memory.valid_from
                else None
            ),
            "valid_until": (
                memory.valid_until.isoformat()
                if memory.valid_until
                else None
            ),
            "status": memory.status.value,
            "version": memory.version,
            "importance": memory.importance,
            "confidence": memory.confidence,
            "scope": memory.scope,
            "entity_ids": [
                str(item) for item in memory.entity_ids
            ],
            "supersedes": [
                str(item) for item in memory.supersedes
            ],
            "metadata": memory.metadata,
        }

        return json.dumps(
            data,
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _deserialize_memory(
        memory_id: str,
        record_json: str,
    ) -> Memory:
        try:
            data = json.loads(record_json)

            return Memory(
                memory_id=MemoryId(value=memory_id),
                content=data["content"],
                memory_type=MemoryType(data["memory_type"]),
                evidence_ids=tuple(
                    EvidenceId(value=value)
                    for value in data["evidence_ids"]
                ),
                created_at=datetime.fromisoformat(
                    data["created_at"]
                ),
                updated_at=datetime.fromisoformat(
                    data["updated_at"]
                ),
                learned_at=datetime.fromisoformat(
                    data["learned_at"]
                ),
                valid_from=(
                    datetime.fromisoformat(data["valid_from"])
                    if data.get("valid_from")
                    else None
                ),
                valid_until=(
                    datetime.fromisoformat(data["valid_until"])
                    if data.get("valid_until")
                    else None
                ),
                status=MemoryStatus(data["status"]),
                version=data["version"],
                importance=data["importance"],
                confidence=data["confidence"],
                scope=data["scope"],
                entity_ids=tuple(
                    EntityId(value=value)
                    for value in data.get("entity_ids", [])
                ),
                supersedes=tuple(
                    MemoryId(value=value)
                    for value in data.get("supersedes", [])
                ),
                metadata=data.get("metadata", {}),
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise RuntimeError(
                f"Invalid SQLite memory record: {memory_id}"
            ) from exc

    @staticmethod
    def _serialize_event(event: MemoryDomainEvent) -> str:
        data = {
            "event_id": str(event.event_id),
            "event_type": event.event_type.value,
            "memory_id": str(event.memory_id),
            "memory_version": event.memory_version,
            "occurred_at": event.occurred_at.isoformat(),
            "operation_id": event.operation_id,
            "metadata": event.metadata,
        }

        return json.dumps(
            data,
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _deserialize_event(
        record_json: str,
    ) -> MemoryDomainEvent:
        try:
            data = json.loads(record_json)

            return MemoryDomainEvent(
                event_id=EventId(value=data["event_id"]),
                event_type=MemoryEventType(data["event_type"]),
                memory_id=MemoryId(value=data["memory_id"]),
                memory_version=int(data["memory_version"]),
                occurred_at=datetime.fromisoformat(
                    data["occurred_at"]
                ),
                operation_id=data.get("operation_id"),
                metadata=data.get("metadata", {}),
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise RuntimeError(
                "Invalid SQLite domain event record"
            ) from exc

    @staticmethod
    def _validate_event(
        memory: Memory,
        event: MemoryDomainEvent,
    ) -> None:
        if event.memory_id != memory.memory_id:
            raise ValueError(
                "Event memory ID must match the memory"
            )

        if event.memory_version != memory.version:
            raise ValueError(
                "Event version must match the memory"
            )

    def create(
        self,
        memory: Memory,
        event: MemoryDomainEvent,
        *,
        evidence: Evidence | None = None,
    ) -> Memory:
        """Atomically create a memory, optional evidence metadata, and its creation event."""
        self._validate_event(memory, event)

        if event.event_type != MemoryEventType.MEMORY_CREATED:
            raise ValueError(
                "A new memory requires a MEMORY_CREATED event"
            )

        with self._lock, self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")

                if evidence is not None:
                    self._insert_evidence(connection, evidence)

                connection.execute(
                    """
                    INSERT INTO memories(
                        memory_id, version, scope, status, normalized_hash, record_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(memory.memory_id),
                        memory.version,
                        memory.scope,
                        memory.status.value,
                        normalize_content_hash(memory.content),
                        self._serialize_memory(memory),
                    ),
                )

                self._insert_event(connection, event)
                self._enqueue_index_sync(connection, memory)
                connection.commit()

            except sqlite3.IntegrityError as exc:
                connection.rollback()
                if "memories.scope, memories.normalized_hash" in str(exc) or "idx_memories_active_dedup" in str(exc):
                    existing = connection.execute(
                        "SELECT memory_id FROM memories WHERE scope = ? AND status = 'active' AND normalized_hash = ?",
                        (memory.scope, normalize_content_hash(memory.content)),
                    ).fetchone()
                    raise DuplicateMemoryError(
                        "An equivalent active memory already exists.",
                        existing_memory_id=existing["memory_id"] if existing else None,
                    ) from exc
                raise
            except Exception:
                connection.rollback()
                raise

        return memory

    @staticmethod
    def _insert_evidence(connection: sqlite3.Connection, evidence: Evidence) -> None:
        connection.execute(
            """
            INSERT INTO evidence_records(
                evidence_id, source, content_hash, observed_at,
                source_uri, source_span, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(evidence.evidence_id),
                evidence.source,
                evidence.content_hash,
                evidence.observed_at.isoformat(),
                evidence.source_uri,
                evidence.source_span,
                json.dumps(evidence.metadata, ensure_ascii=False, sort_keys=True),
            ),
        )

    def get_evidence(self, evidence_id: EvidenceId) -> Evidence:
        """Retrieve one evidence record from SQLite."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT evidence_id, source, content_hash, observed_at,
                       source_uri, source_span, metadata_json
                FROM evidence_records
                WHERE evidence_id = ?
                """,
                (str(evidence_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"Evidence not found: {evidence_id}")
        return Evidence(
            evidence_id=EvidenceId(value=row["evidence_id"]),
            source=row["source"],
            content_hash=row["content_hash"],
            observed_at=datetime.fromisoformat(row["observed_at"]),
            source_uri=row["source_uri"],
            source_span=row["source_span"],
            metadata=json.loads(row["metadata_json"]),
        )

    def list_referenced_evidence_hashes(self) -> set[str]:
        """Return all content hashes referenced by evidence_records in SQLite."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT DISTINCT content_hash FROM evidence_records"
            ).fetchall()
        return {row["content_hash"] for row in rows}

    def create_superseding(
        self,
        memory: Memory,
        creation_event: MemoryDomainEvent,
        superseded: Memory,
        transition_event: MemoryDomainEvent,
        *,
        expected_version: int,
        evidence: Evidence | None = None,
    ) -> tuple[Memory, Memory]:
        """Atomically add a replacement and supersede its prior version."""
        self._validate_event(memory, creation_event)
        self._validate_event(superseded, transition_event)
        if creation_event.event_type != MemoryEventType.MEMORY_CREATED:
            raise ValueError("Replacement requires a MEMORY_CREATED event")
        if transition_event.event_type != MemoryEventType.MEMORY_SUPERSEDED:
            raise ValueError("Prior memory requires a superseded event")
        if superseded.version != expected_version + 1 or superseded.status != MemoryStatus.SUPERSEDED:
            raise ValueError("Invalid superseded memory version or status")

        with self._lock, self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT version, record_json FROM memories WHERE memory_id = ?",
                    (str(superseded.memory_id),),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Memory not found: {superseded.memory_id}")
                if row["version"] != expected_version:
                    raise MemoryVersionConflictError(
                        f"Expected version {expected_version}; found {row['version']}"
                    )
                current = self._deserialize_memory(str(superseded.memory_id), row["record_json"])
                if superseded.created_at != current.created_at:
                    raise ValueError("created_at cannot change")

                if evidence is not None:
                    self._insert_evidence(connection, evidence)

                connection.execute(
                    "INSERT INTO memories(memory_id, version, scope, status, normalized_hash, record_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        str(memory.memory_id),
                        memory.version,
                        memory.scope,
                        memory.status.value,
                        normalize_content_hash(memory.content),
                        self._serialize_memory(memory),
                    ),
                )
                connection.execute(
                    "UPDATE memories SET version = ?, scope = ?, status = ?, normalized_hash = ?, record_json = ? WHERE memory_id = ?",
                    (
                        superseded.version,
                        superseded.scope,
                        superseded.status.value,
                        normalize_content_hash(superseded.content),
                        self._serialize_memory(superseded),
                        str(superseded.memory_id),
                    ),
                )
                self._insert_event(connection, creation_event)
                self._insert_event(connection, transition_event)
                self._enqueue_index_sync(connection, memory)
                self._enqueue_index_sync(connection, superseded)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return memory, superseded
    @staticmethod
    def _enqueue_index_sync(
        connection: sqlite3.Connection,
        memory: Memory,
    ) -> None:
        """Record the latest memory version requiring index synchronization."""
        connection.execute(
            """
            INSERT INTO index_sync_jobs (
                memory_id,
                requested_version,
                attempts,
                last_error,
                updated_at,
                status
            )
            VALUES (?, ?, 0, NULL, ?, 'pending')
            ON CONFLICT(memory_id) DO UPDATE SET
                requested_version = excluded.requested_version,
                attempts = 0,
                last_error = NULL,
                status = 'pending',
                updated_at = excluded.updated_at
            """,
            (
                str(memory.memory_id),
                memory.version,
                memory.updated_at.isoformat(),
            ),
        )



    def update(
        self,
        memory: Memory,
        event: MemoryDomainEvent,
        *,
        expected_version: int,
        evidence: Evidence | None = None,
    ) -> Memory:
        """Atomically update a memory and append its event."""
        self._validate_event(memory, event)

        with self._lock, self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                if evidence is not None:
                    self._insert_evidence(connection, evidence)

                row = connection.execute(
                    """
                    SELECT version
                    FROM memories
                    WHERE memory_id = ?
                    """,
                    (str(memory.memory_id),),
                ).fetchone()

                if row is None:
                    raise KeyError(
                        f"Memory not found: {memory.memory_id}"
                    )

                # Check the stored version first.
                if row["version"] != expected_version:
                    raise MemoryVersionConflictError(
                        f"Expected version {expected_version}; "
                        f"found {row['version']}"
                    )

                # Only a valid, current update reaches this check.
                if memory.version != expected_version + 1:
                    raise ValueError(
                        "Updated version must be expected_version + 1"
                    )

                if event.event_type == MemoryEventType.MEMORY_CREATED:
                    raise ValueError(
                        "An update cannot use MEMORY_CREATED"
                    )

                connection.execute(
                    """
                    UPDATE memories
                    SET version = ?, scope = ?, status = ?, normalized_hash = ?, record_json = ?
                    WHERE memory_id = ?
                    """,
                    (
                        memory.version,
                        memory.scope,
                        memory.status.value,
                        normalize_content_hash(memory.content),
                        self._serialize_memory(memory),
                        str(memory.memory_id),
                    ),
                )

                self._insert_event(connection, event)
                self._enqueue_index_sync(connection, memory)
                connection.commit()

            except sqlite3.IntegrityError as exc:
                connection.rollback()
                if "memories.scope, memories.normalized_hash" in str(exc) or "idx_memories_active_dedup" in str(exc):
                    existing = connection.execute(
                        "SELECT memory_id FROM memories WHERE scope = ? AND status = 'active' AND normalized_hash = ?",
                        (memory.scope, normalize_content_hash(memory.content)),
                    ).fetchone()
                    raise DuplicateMemoryError(
                        "An equivalent active memory already exists.",
                        existing_memory_id=existing["memory_id"] if existing else None,
                    ) from exc
                raise
            except Exception:
                connection.rollback()
                raise

        return memory



    def transition(
        self,
        memory: Memory,
        event: MemoryDomainEvent,
        *,
        expected_version: int,
    ) -> Memory:
        """Atomically persist a lifecycle transition and its event."""
        self._validate_event(memory, event)

        allowed_events = {
            MemoryEventType.MEMORY_SUPERSEDED,
            MemoryEventType.MEMORY_ARCHIVED,
        }

        if event.event_type not in allowed_events:
            raise ValueError(
                "Transition requires a superseded or archived event"
            )

        with self._lock, self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")

                row = connection.execute(
                    """
                    SELECT version, record_json
                    FROM memories
                    WHERE memory_id = ?
                    """,
                    (str(memory.memory_id),),
                ).fetchone()

                if row is None:
                    raise KeyError(
                        f"Memory not found: {memory.memory_id}"
                    )

                if row["version"] != expected_version:
                    raise MemoryVersionConflictError(
                        f"Expected version {expected_version}; "
                        f"found {row['version']}"
                    )

                if memory.version != expected_version + 1:
                    raise ValueError(
                        "Updated version must be expected_version + 1"
                    )

                current = self._deserialize_memory(
                    str(memory.memory_id),
                    row["record_json"],
                )

                if memory.created_at != current.created_at:
                    raise ValueError("created_at cannot change")

                expected_status = {
                    MemoryEventType.MEMORY_SUPERSEDED: (
                        MemoryStatus.SUPERSEDED
                    ),
                    MemoryEventType.MEMORY_ARCHIVED: (
                        MemoryStatus.ARCHIVED
                    ),
                }[event.event_type]

                if memory.status != expected_status:
                    raise ValueError(
                        "Memory status does not match transition event"
                    )

                connection.execute(
                    """
                    UPDATE memories
                    SET version = ?, scope = ?, status = ?, normalized_hash = ?, record_json = ?
                    WHERE memory_id = ?
                    """,
                    (
                        memory.version,
                        memory.scope,
                        memory.status.value,
                        normalize_content_hash(memory.content),
                        self._serialize_memory(memory),
                        str(memory.memory_id),
                    ),
                )

                self._insert_event(connection, event)
                self._enqueue_index_sync(connection, memory)
                connection.commit()

            except sqlite3.IntegrityError as exc:
                connection.rollback()
                if "memories.scope, memories.normalized_hash" in str(exc) or "idx_memories_active_dedup" in str(exc):
                    existing = connection.execute(
                        "SELECT memory_id FROM memories WHERE scope = ? AND status = 'active' AND normalized_hash = ?",
                        (memory.scope, normalize_content_hash(memory.content)),
                    ).fetchone()
                    raise DuplicateMemoryError(
                        "An equivalent active memory already exists.",
                        existing_memory_id=existing["memory_id"] if existing else None,
                    ) from exc
                raise
            except Exception:
                connection.rollback()
                raise

        return memory






    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        event: MemoryDomainEvent,
    ) -> None:
        connection.execute(
            """
            INSERT INTO domain_events(
                event_id,
                memory_id,
                memory_version,
                occurred_at,
                record_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(event.event_id),
                str(event.memory_id),
                event.memory_version,
                event.occurred_at.isoformat(),
                SQLiteMemoryRepository._serialize_event(event),
            ),
        )

    def get(self, memory_id: MemoryId) -> Memory:
        """Retrieve a canonical memory."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT record_json
                FROM memories
                WHERE memory_id = ?
                """,
                (str(memory_id),),
            ).fetchone()

        if row is None:
            raise KeyError(f"Memory not found: {memory_id}")

        return self._deserialize_memory(
            str(memory_id),
            row["record_json"],
        )

    def list_memories(self) -> tuple[Memory, ...]:
        """Return all canonical memories."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT memory_id, record_json
                FROM memories
                ORDER BY memory_id
                """
            ).fetchall()

        return tuple(
            self._deserialize_memory(
                row["memory_id"],
                row["record_json"],
            )
            for row in rows
        )

    def list_events(self) -> tuple[MemoryDomainEvent, ...]:
        """Return all events in insertion order."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT record_json
                FROM domain_events
                ORDER BY rowid
                """
            ).fetchall()

        return tuple(
            self._deserialize_event(row["record_json"])
            for row in rows
        )

    def list_events_for_memory(
        self,
        memory_id: MemoryId,
    ) -> tuple[MemoryDomainEvent, ...]:
        """Return events for one memory in insertion order."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT record_json
                FROM domain_events
                WHERE memory_id = ?
                ORDER BY rowid
                """,
                (str(memory_id),),
            ).fetchall()

        return tuple(
            self._deserialize_event(row["record_json"])
            for row in rows
        )

    def upsert_dream_relationship(
        self,
        first_memory_id: str,
        second_memory_id: str,
        *,
        relation_type: str,
        confidence: float,
        reason: str = "",
    ) -> dict:
        """Persist a provenance-linked Dream relationship canonically."""
        from uuid import NAMESPACE_URL, uuid5

        if first_memory_id == second_memory_id:
            raise ValueError("A memory cannot relate to itself")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        relation = relation_type.strip().lower()
        if not relation or not relation.replace("_", "").isalnum():
            raise ValueError("Invalid relationship type")
        first_id, second_id = sorted((first_memory_id, second_memory_id))
        relationship_id = str(uuid5(
            NAMESPACE_URL,
            f"cognitive-memory:{first_id}:{second_id}:{relation}",
        ))
        now = datetime.now().astimezone().isoformat()

        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT memory_id, record_json FROM memories WHERE memory_id IN (?, ?)",
                (first_id, second_id),
            ).fetchall()
            if len(rows) != 2:
                raise KeyError("Relationship memory endpoint is missing")
            memories = {
                row["memory_id"]: self._deserialize_memory(
                    row["memory_id"], row["record_json"]
                )
                for row in rows
            }
            first, second = memories[first_id], memories[second_id]
            if first.status != MemoryStatus.ACTIVE or second.status != MemoryStatus.ACTIVE:
                raise ValueError("Dream relationships require active memories")
            if first.scope != second.scope:
                raise ValueError("Dream relationships cannot cross scopes")
            evidence_ids = sorted({
                str(evidence_id)
                for memory in (first, second)
                for evidence_id in memory.evidence_ids
            })
            connection.execute(
                """
                INSERT INTO dream_relationships (
                    relationship_id, source_memory_id, target_memory_id,
                    relation_type, confidence, status, reason, evidence_ids_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
                ON CONFLICT(relationship_id) DO UPDATE SET
                    confidence = excluded.confidence,
                    status = excluded.status,
                    reason = excluded.reason,
                    evidence_ids_json = excluded.evidence_ids_json,
                    updated_at = excluded.updated_at
                """,
                (relationship_id, first_id, second_id, relation, confidence,
                 reason, json.dumps(evidence_ids), now, now),
            )
            connection.commit()

        return {
            "relationship_id": relationship_id,
            "source_memory_id": first_id,
            "target_memory_id": second_id,
            "relation_type": relation,
            "confidence": confidence,
            "status": "active",
            "reason": reason,
            "evidence_ids": evidence_ids,
        }

    def list_dream_relationships(self) -> tuple[dict, ...]:
        """Return canonical Dream relationships for graph reconstruction."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM dream_relationships ORDER BY relationship_id"
            ).fetchall()
        return tuple({
            "relationship_id": row["relationship_id"],
            "source_memory_id": row["source_memory_id"],
            "target_memory_id": row["target_memory_id"],
            "relation_type": row["relation_type"],
            "confidence": row["confidence"],
            "status": row["status"],
            "reason": row["reason"],
            "evidence_ids": json.loads(row["evidence_ids_json"]),
        } for row in rows)

    def list_pending_index_sync_jobs(self) -> tuple[dict, ...]:
        """Return every outstanding pending index synchronization job."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT memory_id, requested_version, attempts,
                       last_error, updated_at, status
                FROM index_sync_jobs
                WHERE status = 'pending'
                ORDER BY updated_at, memory_id
                """
            ).fetchall()
        return tuple(dict(row) for row in rows)

    def list_dead_letter_index_sync_jobs(self) -> tuple[dict, ...]:
        """Return index synchronization jobs that exhausted max attempts."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT memory_id, requested_version, attempts,
                       last_error, updated_at, status
                FROM index_sync_jobs
                WHERE status = 'dead_letter'
                ORDER BY updated_at, memory_id
                """
            ).fetchall()
        return tuple(dict(row) for row in rows)

    def dead_letter_count(self) -> int:
        """Return count of dead-lettered index sync jobs."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM index_sync_jobs WHERE status = 'dead_letter'"
            ).fetchone()
        return int(row[0]) if row else 0

    def list_retryable_index_sync_jobs(self) -> tuple[dict, ...]:
        """Return outstanding jobs whose bounded retry delay has elapsed."""
        now = datetime.now().astimezone()
        retryable = []
        for row in self.list_pending_index_sync_jobs():
            delay = min(2 ** min(int(row["attempts"]), 8), 300)
            try:
                updated_at = datetime.fromisoformat(row["updated_at"])
                if updated_at.tzinfo is None:
                    updated_at = updated_at.replace(tzinfo=now.tzinfo)
            except (TypeError, ValueError):
                updated_at = now
            if (now - updated_at).total_seconds() >= delay:
                retryable.append(row)
        return tuple(retryable)

    def mark_index_sync_failure(
        self,
        memory_id: str,
        requested_version: int,
        error: str,
    ) -> None:
        """Record a failed attempt and dead-letter poison jobs at max attempts."""
        import logging
        import os

        max_attempts = max(1, int(os.getenv("MEMORY_INDEX_SYNC_MAX_ATTEMPTS", "10")))
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE index_sync_jobs
                SET attempts = attempts + 1,
                    last_error = ?,
                    updated_at = ?,
                    status = CASE
                        WHEN attempts + 1 >= ? THEN 'dead_letter'
                        ELSE 'pending'
                    END
                WHERE memory_id = ?
                  AND requested_version = ?
                """,
                (
                    error,
                    datetime.now().astimezone().isoformat(),
                    max_attempts,
                    memory_id,
                    requested_version,
                ),
            )
            row = connection.execute(
                "SELECT status, attempts FROM index_sync_jobs WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if row and row["status"] == "dead_letter":
                logging.getLogger(__name__).error(
                    "Index sync job moved to dead_letter: memory_id=%s attempts=%s",
                    memory_id,
                    row["attempts"],
                )

    def mark_index_sync_success(
        self,
        memory_id: str,
        requested_version: int,
    ) -> None:
        """Remove a job only if its requested version still matches."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                DELETE FROM index_sync_jobs
                WHERE memory_id = ?
                  AND requested_version = ?
                """,
                (memory_id, requested_version),
            )

    def upsert_entity(self, entity: Entity) -> Entity:
        """Persist or update a canonical entity record."""
        payload = json.dumps(
            {
                "entity_id": str(entity.entity_id),
                "name": entity.name,
                "entity_type": entity.entity_type,
                "scope": entity.scope,
                "aliases": list(entity.aliases),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO entities(entity_id, scope, name, entity_type, record_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    scope = excluded.scope,
                    name = excluded.name,
                    entity_type = excluded.entity_type,
                    record_json = excluded.record_json
                """,
                (
                    str(entity.entity_id),
                    entity.scope,
                    entity.name,
                    entity.entity_type,
                    payload,
                ),
            )
            connection.commit()
        return entity

    def list_entities(self, scope: str | None = None) -> tuple[Entity, ...]:
        """List persisted entities, optionally filtered by scope."""
        with self._lock, self._connect() as connection:
            if scope is None:
                rows = connection.execute(
                    "SELECT record_json FROM entities ORDER BY name"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT record_json FROM entities WHERE scope = ? ORDER BY name",
                    (scope,),
                ).fetchall()
        entities = []
        for row in rows:
            data = json.loads(row["record_json"])
            entities.append(
                Entity(
                    entity_id=EntityId(value=data["entity_id"]),
                    name=data["name"],
                    entity_type=data["entity_type"],
                    scope=data.get("scope", "user"),
                    aliases=tuple(data.get("aliases", ())),
                )
            )
        return tuple(entities)

    def claim_idempotency_key(
        self,
        principal_id: str,
        idempotency_key: str,
        method: str,
        path: str,
        *,
        request_hash: str,
        ttl_seconds: int,
    ) -> dict[str, Any]:
        """Atomically claim an idempotency key or return its current state."""
        from datetime import timedelta

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        expires_iso = (now + timedelta(seconds=ttl_seconds)).isoformat()

        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "DELETE FROM idempotency_keys WHERE expires_at <= ?",
                    (now_iso,),
                )
                row = connection.execute(
                    """
                    SELECT request_hash, status, status_code, response_json
                    FROM idempotency_keys
                    WHERE principal_id = ? AND method = ? AND path = ? AND idempotency_key = ?
                    """,
                    (principal_id, method, path, idempotency_key),
                ).fetchone()

                if row is not None:
                    connection.commit()
                    if row["status"] == "in_progress":
                        return {"state": "in_progress"}
                    if row["request_hash"] != request_hash:
                        return {"state": "mismatch"}
                    return {
                        "state": "completed",
                        "status_code": int(row["status_code"]),
                        "response_json": row["response_json"],
                    }

                connection.execute(
                    """
                    INSERT INTO idempotency_keys(
                        principal_id, idempotency_key, method, path,
                        request_hash, status, status_code, response_json,
                        created_at, expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'in_progress', 0, '', ?, ?)
                    """,
                    (
                        principal_id,
                        idempotency_key,
                        method,
                        path,
                        request_hash,
                        now_iso,
                        expires_iso,
                    ),
                )
                connection.commit()
                return {"state": "claimed"}
            except Exception:
                connection.rollback()
                raise

    def complete_idempotency_key(
        self,
        principal_id: str,
        idempotency_key: str,
        method: str,
        path: str,
        *,
        status_code: int,
        response_json: str,
        ttl_seconds: int,
    ) -> None:
        """Mark an in-progress idempotency key completed with its cached response."""
        from datetime import timedelta

        now = datetime.now(timezone.utc)
        expires_iso = (now + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE idempotency_keys
                SET status = 'completed',
                    status_code = ?,
                    response_json = ?,
                    expires_at = ?
                WHERE principal_id = ? AND method = ? AND path = ? AND idempotency_key = ?
                """,
                (
                    status_code,
                    response_json,
                    expires_iso,
                    principal_id,
                    method,
                    path,
                    idempotency_key,
                ),
            )
            connection.commit()

    def release_idempotency_key(
        self,
        principal_id: str,
        idempotency_key: str,
        method: str,
        path: str,
    ) -> None:
        """Remove an in-progress idempotency key on 5xx, oversized body, or failure."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                DELETE FROM idempotency_keys
                WHERE principal_id = ? AND method = ? AND path = ? AND idempotency_key = ?
                  AND status = 'in_progress'
                """,
                (principal_id, method, path, idempotency_key),
            )
            connection.commit()
