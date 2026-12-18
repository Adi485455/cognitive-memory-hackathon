"""Coordinate derived graph/vector indexes with canonical SQLite memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from memory_engine.kernel.ids import MemoryId
from memory_engine.kernel.models import Memory, MemoryStatus


class MemoryVectorIndex(Protocol):
    """Required interface for a vector index."""

    def upsert(self, memory: Memory) -> None: ...
    def delete(self, memory_id: str) -> None: ...


class MemoryGraphIndex(Protocol):
    """Required interface for a graph index."""

    def upsert_memory(self, memory: Memory) -> None: ...

    def expand_from_memories(
        self,
        memory_ids: list[str],
        *,
        scope: str,
        limit: int,
    ) -> list[dict]: ...

    def upsert_memory_relationship(
        self,
        first_memory_id: str,
        second_memory_id: str,
        *,
        relation_type: str,
        confidence: float,
        status: str = "active",
        reason: str = "",
        evidence_ids: list[str] | tuple[str, ...] = (),
        relationship_id: str | None = None,
    ) -> None: ...


class CanonicalMemorySource(Protocol):
    """Read-only interface to canonical memory records."""

    def list_memories(self) -> tuple[Memory, ...]: ...
    def get(self, memory_id: MemoryId) -> Memory: ...


class IndexSyncJobRepository(Protocol):
    """Persistence interface for synchronization jobs."""

    def list_pending_index_sync_jobs(self) -> tuple[dict, ...]: ...

    def mark_index_sync_failure(
        self,
        memory_id: str,
        requested_version: int,
        error: str,
    ) -> None: ...

    def mark_index_sync_success(
        self,
        memory_id: str,
        requested_version: int,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class IndexSyncResult:
    """Outcome of synchronizing one memory."""

    memory_id: str
    graph_synced: bool
    vector_synced: bool
    errors: tuple[str, ...]

    @property
    def successful(self) -> bool:
        return self.graph_synced and self.vector_synced


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Summary of rebuilding derived indexes from canonical records."""

    total: int
    successful: int
    failed: int
    results: tuple[IndexSyncResult, ...]


class IndexSynchronizer:
    """Synchronize derived indexes while SQLite remains authoritative."""

    def __init__(
        self,
        canonical_source: CanonicalMemorySource,
        graph_index: MemoryGraphIndex,
        vector_index: MemoryVectorIndex,
        job_repository: IndexSyncJobRepository | None = None,
    ) -> None:
        self.canonical_source = canonical_source
        self.graph_index = graph_index
        self.vector_index = vector_index
        self.job_repository = job_repository

    def sync_memory(self, memory: Memory) -> IndexSyncResult:
        """Attempt both indexes and persist the outcome when configured."""
        errors: list[str] = []
        graph_synced = False
        vector_synced = False

        try:
            self.graph_index.upsert_memory(memory)
            graph_synced = True
        except Exception as exc:
            errors.append(f"graph: {type(exc).__name__}: {exc}")

        try:
            if memory.status == MemoryStatus.ACTIVE:
                self.vector_index.upsert(memory)
            else:
                self.vector_index.delete(str(memory.memory_id))
            vector_synced = True
        except Exception as exc:
            errors.append(f"vector: {type(exc).__name__}: {exc}")

        result = IndexSyncResult(
            memory_id=str(memory.memory_id),
            graph_synced=graph_synced,
            vector_synced=vector_synced,
            errors=tuple(errors),
        )

        self._record_result(memory, result)
        return result

    def _record_result(
        self,
        memory: Memory,
        result: IndexSyncResult,
    ) -> None:
        """Update the durable outbox without masking index outcomes."""
        if self.job_repository is None:
            return

        memory_id = str(memory.memory_id)

        try:
            if result.successful:
                self.job_repository.mark_index_sync_success(
                    memory_id,
                    memory.version,
                )
            else:
                self.job_repository.mark_index_sync_failure(
                    memory_id,
                    memory.version,
                    "; ".join(result.errors),
                )
        except Exception:
            # The SQLite outbox itself may be temporarily unavailable.
            # The pending job remains recoverable when its write succeeded.
            pass

    def process_pending(self) -> ReconciliationResult:
        """Retry jobs recorded in the durable outbox."""
        if self.job_repository is None:
            raise RuntimeError(
                "A job repository is required to process pending jobs"
            )

        list_retryable = getattr(
            self.job_repository, "list_retryable_index_sync_jobs", None
        )
        jobs = (
            list_retryable()
            if list_retryable is not None
            else self.job_repository.list_pending_index_sync_jobs()
        )
        results: list[IndexSyncResult] = []

        for job in jobs:
            memory_id = job["memory_id"]

            try:
                memory = self.canonical_source.get(
                    MemoryId(value=memory_id)
                )
            except KeyError:
                # Do not delete a job automatically when its canonical
                # record is missing; preserve it for investigation.
                continue

            # Always synchronize the latest canonical version.
            results.append(self.sync_memory(memory))

        successful = sum(result.successful for result in results)

        return ReconciliationResult(
            total=len(results),
            successful=successful,
            failed=len(results) - successful,
            results=tuple(results),
        )

    def reconcile(self) -> ReconciliationResult:
        """Reindex canonical memories and canonical Dream relationships."""
        memories = self.canonical_source.list_memories()
        results = [self.sync_memory(memory) for memory in memories]

        list_relationships = getattr(
            self.job_repository, "list_dream_relationships", None
        )
        if list_relationships is not None:
            for relationship in list_relationships():
                try:
                    self.graph_index.upsert_memory_relationship(
                        relationship["source_memory_id"],
                        relationship["target_memory_id"],
                        relation_type=relationship["relation_type"],
                        confidence=relationship["confidence"],
                        status=relationship["status"],
                        reason=relationship["reason"],
                        evidence_ids=relationship["evidence_ids"],
                        relationship_id=relationship["relationship_id"],
                    )
                except Exception as exc:
                    results.append(IndexSyncResult(
                        memory_id=relationship["relationship_id"],
                        graph_synced=False,
                        vector_synced=True,
                        errors=(f"graph relationship: {type(exc).__name__}: {exc}",),
                    ))
                else:
                    results.append(IndexSyncResult(
                        memory_id=relationship["relationship_id"],
                        graph_synced=True,
                        vector_synced=True,
                        errors=(),
                    ))

        successful = sum(result.successful for result in results)
        return ReconciliationResult(
            total=len(results),
            successful=successful,
            failed=len(results) - successful,
            results=tuple(results),
        )
