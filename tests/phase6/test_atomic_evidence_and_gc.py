"""Tests for atomic SQLite evidence+memory persistence and ObjectStore GC sweeper."""

import sqlite3

import pytest

from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.kernel.events import MemoryDomainEvent, MemoryEventType
from memory_engine.kernel.ids import EventId, MemoryId
from memory_engine.kernel.models import Memory, MemoryType
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


def test_atomic_evidence_rolls_back_on_memory_failure_and_gc_sweeps_orphan(tmp_path):
    root = tmp_path / "atomic_ev"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    obj_store = ObjectStore(root / "objects")
    evidence_reg = EvidenceRegistry(root / "evidence", obj_store, sqlite_repository=repo)
    service = PersistentMemoryService(repo)
    orchestrator = MemoryOrchestrator(service, evidence_reg)

    # 1. Successful atomic creation
    res = orchestrator.process("Valid atomic memory", source="test", scope="user")
    assert res.memory is not None
    kept_ev = repo.get_evidence(res.memory.evidence_ids[0])
    assert obj_store.exists(kept_ev.content_hash)

    # 2. Prepare evidence bytes, then force SQLite memory insert failure (duplicate memory_id)
    orphan_ev = evidence_reg.prepare(b"Orphaned bytes on rollback", source="test")
    orphan_hash = orphan_ev.content_hash
    assert obj_store.exists(orphan_hash)

    bad_mem = Memory(
        memory_id=res.memory.memory_id,  # PK collision forces rollback!
        content="Different content",
        memory_type=MemoryType.SEMANTIC,
        evidence_ids=(orphan_ev.evidence_id,),
        scope="user",
    )
    bad_event = MemoryDomainEvent(
        event_id=EventId.new(),
        event_type=MemoryEventType.MEMORY_CREATED,
        memory_id=res.memory.memory_id,
        memory_version=1,
    )
    with pytest.raises(sqlite3.IntegrityError):
        repo.create(bad_mem, bad_event, evidence=orphan_ev)

    # Evidence metadata must NOT exist in SQLite
    with pytest.raises(KeyError):
        repo.get_evidence(orphan_ev.evidence_id)

    # GC sweeper deletes only the unreferenced orphan blob
    referenced = repo.list_referenced_evidence_hashes()
    assert kept_ev.content_hash in referenced
    assert orphan_hash not in referenced

    swept = obj_store.sweep_orphans(referenced, min_age_seconds=0.0)
    assert swept == 1
    assert not obj_store.exists(orphan_hash)
    assert obj_store.exists(kept_ev.content_hash)


def test_sweep_orphans_respects_default_1h_min_age(tmp_path):
    import os, time

    obj_store = ObjectStore(tmp_path / "objects")
    fresh_hash = obj_store.put(b"just written before commit")
    old_hash = obj_store.put(b"abandoned two hours ago")

    # Age old_hash by 2 hours
    old_path = obj_store._path_for(old_hash)
    two_hours_ago = time.time() - 7200
    os.utime(old_path, (two_hours_ago, two_hours_ago))

    # Default sweep (3600s min age) deletes old_hash but spares fresh_hash
    swept = obj_store.sweep_orphans(set())
    assert swept == 1
    assert obj_store.exists(fresh_hash)
    assert not obj_store.exists(old_hash)
