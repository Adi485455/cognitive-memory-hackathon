"""Contract tests for MemoryRepositoryProtocol implementations."""

import pytest

from memory_engine.kernel.events import MemoryDomainEvent, MemoryEventType
from memory_engine.kernel.ids import EntityId, EventId, EvidenceId, MemoryId
from memory_engine.kernel.models import Entity, Memory, MemoryStatus, MemoryType
from memory_engine.storage.canonical_repository import (
    MemoryRepositoryProtocol,
    MemoryVersionConflictError,
)
from memory_engine.storage.sqlite_memory_repository import SQLiteMemoryRepository


@pytest.fixture(params=["sqlite"])
def repo(request, tmp_path) -> MemoryRepositoryProtocol:
    if request.param == "sqlite":
        return SQLiteMemoryRepository(tmp_path / "contract.sqlite3")
    raise ValueError(request.param)


def test_repository_satisfies_protocol(repo):
    assert isinstance(repo, MemoryRepositoryProtocol)


def test_repository_crud_versioning_events_and_entities(repo):
    mid = MemoryId.new()
    ev_id = EvidenceId.new()
    mem = Memory(
        memory_id=mid,
        content="Contract test memory",
        memory_type=MemoryType.SEMANTIC,
        evidence_ids=(ev_id,),
        scope="contract",
    )
    created_ev = MemoryDomainEvent(
        event_id=EventId.new(),
        event_type=MemoryEventType.MEMORY_CREATED,
        memory_id=mid,
        memory_version=1,
    )
    repo.create(mem, created_ev)

    assert repo.get(mid).content == "Contract test memory"
    assert len(repo.list_memories()) == 1
    assert len(repo.list_events_for_memory(mid)) == 1

    from dataclasses import replace

    stale_mem = replace(mem, content="Updated", version=2)
    stale_ev = MemoryDomainEvent(
        event_id=EventId.new(),
        event_type=MemoryEventType.MEMORY_UPDATED,
        memory_id=mid,
        memory_version=2,
    )
    with pytest.raises(MemoryVersionConflictError):
        repo.update(stale_mem, stale_ev, expected_version=99)

    repo.update(stale_mem, stale_ev, expected_version=1)
    assert repo.get(mid).version == 2

    archived = replace(stale_mem, status=MemoryStatus.ARCHIVED, version=3)
    arch_ev = MemoryDomainEvent(
        event_id=EventId.new(),
        event_type=MemoryEventType.MEMORY_ARCHIVED,
        memory_id=mid,
        memory_version=3,
    )
    repo.transition(archived, arch_ev, expected_version=2)
    assert repo.get(mid).status == MemoryStatus.ARCHIVED
    assert len(repo.list_events_for_memory(mid)) == 3

    ent = Entity(entity_id=EntityId.new(), name="ContractEntity", entity_type="project", scope="contract")
    repo.upsert_entity(ent)
    assert len(repo.list_entities(scope="contract")) == 1
