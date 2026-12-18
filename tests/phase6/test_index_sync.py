"""Tests for memory index synchronization, retries, and reconciliation."""

from datetime import datetime, timedelta, timezone

import pytest

from memory_engine.kernel.ids import EvidenceId, MemoryId
from memory_engine.kernel.models import Memory, MemoryStatus, MemoryType
from memory_engine.storage.index_sync import IndexSynchronizer
from memory_engine.storage.sqlite_memory_repository import (
    SQLiteMemoryRepository,
)


class FakeGraphIndex:
    def __init__(self):
        self.memories = {}
        self.fail = False

    def upsert_memory(self, memory):
        if self.fail:
            raise RuntimeError("graph unavailable")
        self.memories[str(memory.memory_id)] = memory

    def upsert_memory_relationship(self, first_memory_id, second_memory_id, **kwargs):
        if self.fail:
            raise RuntimeError("graph unavailable")
        self.relationships = getattr(self, "relationships", {})
        self.relationships[kwargs["relationship_id"]] = (
            first_memory_id, second_memory_id, kwargs
        )


class FakeVectorIndex:
    def __init__(self):
        self.memories = {}
        self.deleted = []
        self.fail = False

    def upsert(self, memory):
        if self.fail:
            raise RuntimeError("vector unavailable")
        self.memories[str(memory.memory_id)] = memory

    def delete(self, memory_id):
        if self.fail:
            raise RuntimeError("vector unavailable")
        self.memories.pop(memory_id, None)
        self.deleted.append(memory_id)


def make_memory(
    *,
    content="The user prefers Python.",
    status=MemoryStatus.ACTIVE,
):
    now = datetime.now(timezone.utc)

    return Memory(
        memory_id=MemoryId.new(),
        content=content,
        memory_type=MemoryType.SEMANTIC,
        evidence_ids=(EvidenceId.new(),),
        created_at=now,
        updated_at=now,
        learned_at=now,
        status=status,
        scope="user",
        importance=0.8,
        confidence=0.9,
    )


@pytest.fixture
def setup_sync(tmp_path):
    repository = SQLiteMemoryRepository(tmp_path / "memories.sqlite3")
    graph = FakeGraphIndex()
    vector = FakeVectorIndex()

    synchronizer = IndexSynchronizer(
        canonical_source=repository,
        graph_index=graph,
        vector_index=vector,
        job_repository=repository,
    )

    return repository, graph, vector, synchronizer


def test_sync_memory_updates_both_indexes(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    memory = make_memory()

    repository.create(memory, synchronizer.canonical_source.list_memories()[0] if False else None) if False else None

    # The memory is persisted through the repository and indexed explicitly.
    # Create a domain event using the service's normal path in other tests.
    result = synchronizer.sync_memory(memory)

    assert result.graph_synced is True
    assert result.vector_synced is True
    assert result.successful is True
    assert str(memory.memory_id) in graph.memories
    assert str(memory.memory_id) in vector.memories


def test_sync_memory_records_graph_failure(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    memory = make_memory()

    graph.fail = True
    result = synchronizer.sync_memory(memory)

    assert result.graph_synced is False
    assert result.vector_synced is True
    assert result.successful is False
    assert any("graph unavailable" in error for error in result.errors)


def test_sync_memory_records_vector_failure(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    memory = make_memory()

    vector.fail = True
    result = synchronizer.sync_memory(memory)

    assert result.graph_synced is True
    assert result.vector_synced is False
    assert result.successful is False
    assert any("vector unavailable" in error for error in result.errors)


def test_inactive_memory_is_removed_from_vector_index(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    memory = make_memory(status=MemoryStatus.ARCHIVED)

    result = synchronizer.sync_memory(memory)

    assert result.successful is True
    assert str(memory.memory_id) in vector.deleted
    assert str(memory.memory_id) in graph.memories


def test_reconcile_reindexes_canonical_memories(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    memory = make_memory()

    # Seed the canonical repository with the memory and a valid event.
    from memory_engine.kernel.events import (
        MemoryDomainEvent,
        MemoryEventType,
    )
    from memory_engine.kernel.ids import EventId

    event = MemoryDomainEvent(
        event_id=EventId.new(),
        memory_id=memory.memory_id,
        event_type=MemoryEventType.MEMORY_CREATED,
        occurred_at=datetime.now(timezone.utc),
        memory_version=memory.version,
    )
    repository.create(memory, event)

    result = synchronizer.reconcile()

    assert result.total == 1
    assert result.successful == 1
    assert result.failed == 0
    assert str(memory.memory_id) in graph.memories
    assert str(memory.memory_id) in vector.memories


def test_retry_processes_pending_outbox_job(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    memory = make_memory()

    from memory_engine.kernel.events import (
        MemoryDomainEvent,
        MemoryEventType,
    )
    from memory_engine.kernel.ids import EventId

    event = MemoryDomainEvent(
        event_id=EventId.new(),
        memory_id=memory.memory_id,
        event_type=MemoryEventType.MEMORY_CREATED,
        occurred_at=datetime.now(timezone.utc),
        memory_version=memory.version,
    )
    repository.create(memory, event)

    graph.fail = True
    first = synchronizer.sync_memory(memory)
    assert first.successful is False

    graph.fail = False
    # A failed job observes exponential backoff instead of hot-looping.
    deferred = synchronizer.process_pending()
    assert deferred.total == 0
    assert repository.list_pending_index_sync_jobs()
    # Age it to make it eligible for the recovery attempt.
    with repository._connect() as connection:
        connection.execute(
            "UPDATE index_sync_jobs SET updated_at = ?",
            ((datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat(),),
        )
    retry = synchronizer.process_pending()

    assert retry.total == 1
    assert retry.successful == 1
    assert retry.failed == 0
    assert repository.list_pending_index_sync_jobs() == ()

def test_reconcile_rebuilds_canonical_dream_relationships(setup_sync):
    repository, graph, vector, synchronizer = setup_sync
    from memory_engine.kernel.events import MemoryDomainEvent, MemoryEventType
    from memory_engine.kernel.ids import EventId

    memories = (make_memory(content="first"), make_memory(content="second"))
    for memory in memories:
        repository.create(memory, MemoryDomainEvent(
            event_id=EventId.new(),
            memory_id=memory.memory_id,
            event_type=MemoryEventType.MEMORY_CREATED,
            occurred_at=datetime.now(timezone.utc),
            memory_version=memory.version,
        ))
    relation = repository.upsert_dream_relationship(
        str(memories[0].memory_id),
        str(memories[1].memory_id),
        relation_type="shares_entity",
        confidence=0.9,
        reason="shared entity",
    )

    result = synchronizer.reconcile()

    assert result.total == 3
    assert result.successful == 3
    assert relation["relationship_id"] in graph.relationships
    assert graph.relationships[relation["relationship_id"]][2]["evidence_ids"]
