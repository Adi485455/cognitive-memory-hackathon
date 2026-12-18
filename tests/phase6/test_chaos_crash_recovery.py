"""Phase 1 Gate tests: poison-job dead-lettering, Qdrant outage, and SIGKILL chaos recovery."""

import multiprocessing
import os
import signal
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient

from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)
from memory_engine.storage.embeddings import DEFAULT_EMBEDDING_DIMENSION
from memory_engine.storage.in_memory_graph import EmbeddedGraphIndex
from memory_engine.storage.index_sync import IndexSynchronizer
from memory_engine.storage.vector_index import VectorIndex


class FakeEmbedding:
    def embed(self, text: str) -> list[float]:
        vec = [0.0] * DEFAULT_EMBEDDING_DIMENSION
        vec[0] = 1.0
        return vec


class FailingVectorIndex:
    def upsert(self, memory) -> None:
        raise RuntimeError("Qdrant unavailable")

    def delete(self, memory_id: str) -> None:
        raise RuntimeError("Qdrant unavailable")


def test_poison_job_dead_letters_and_reconcile_recovers_after_qdrant_returns(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_INDEX_SYNC_MAX_ATTEMPTS", "3")
    root = tmp_path / "dead_letter"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    ev = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"), sqlite_repository=repo)
    graph = EmbeddedGraphIndex()
    failing_sync = IndexSynchronizer(
        canonical_source=repo,
        graph_index=graph,
        vector_index=FailingVectorIndex(),
        job_repository=repo,
    )
    service = PersistentMemoryService(repo, index_synchronizer=failing_sync)
    orch = MemoryOrchestrator(service, ev)

    res = orch.process("Memory written during Qdrant outage", source="test", scope="user")
    assert res.memory is not None

    # Initial sync failed once (attempts=1); fail 2 more times -> dead_letter at attempts=3
    for _ in range(2):
        failing_sync.sync_memory(res.memory)

    assert repo.dead_letter_count() == 1
    assert repo.list_pending_index_sync_jobs() == ()
    dead = repo.list_dead_letter_index_sync_jobs()
    assert dead[0]["memory_id"] == str(res.memory.memory_id)

    # Qdrant recovers: reconcile repairs drift and clears dead-letter job
    qdrant = QdrantClient(":memory:")
    try:
        real_vec = VectorIndex(
            client=qdrant,
            embedding_service=FakeEmbedding(),
            collection_name=f"rec_{uuid4().hex}",
        )
        healthy_sync = IndexSynchronizer(
            canonical_source=repo,
            graph_index=graph,
            vector_index=real_vec,
            job_repository=repo,
        )
        rec = healthy_sync.reconcile()
        assert rec.successful == 1
        assert rec.failed == 0
        assert repo.dead_letter_count() == 0
        hits = real_vec.search("Qdrant outage", scope="user", limit=5)
        assert len(hits) == 1
        assert hits[0]["memory_id"] == str(res.memory.memory_id)
    finally:
        qdrant.close()


def _chaos_writer_process(db_dir: str, progress_queue) -> None:
    root = Path(db_dir)
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    ev = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"), sqlite_repository=repo)
    service = PersistentMemoryService(repo)
    orch = MemoryOrchestrator(service, ev)
    for i in range(100):
        orch.process(f"Alpha{i} Bravo{i} Charlie{i} Delta{i} Echo{i}", source="chaos", scope="chaos")
        if i == 5:
            progress_queue.put("ready_for_kill")
        time.sleep(0.01)


def test_sigkill_during_writes_preserves_integrity_and_reconcile_heals_drift(tmp_path):
    root = tmp_path / "chaos_kill"
    root.mkdir(parents=True, exist_ok=True)
    SQLiteMemoryRepository(root / "memories.sqlite3")

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_chaos_writer_process, args=(str(root), q))
    proc.start()
    assert q.get(timeout=15) == "ready_for_kill"
    os.kill(proc.pid, signal.SIGKILL)
    proc.join(timeout=5)

    # Restart against the exact same directory after SIGKILL
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    with sqlite3.connect(root / "memories.sqlite3") as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    memories = repo.list_memories()
    assert len(memories) >= 5
    # Zero duplicate contents
    contents = [m.content for m in memories]
    assert len(contents) == len(set(contents))

    # Reconcile against fresh Qdrant + Graph and verify zero index drift
    qdrant = QdrantClient(":memory:")
    try:
        vec = VectorIndex(
            client=qdrant,
            embedding_service=FakeEmbedding(),
            collection_name=f"chaos_{uuid4().hex}",
        )
        graph = EmbeddedGraphIndex()
        sync = IndexSynchronizer(
            canonical_source=repo,
            graph_index=graph,
            vector_index=vec,
            job_repository=repo,
        )
        rec = sync.reconcile()
        assert rec.total == len(memories)
        assert rec.successful == len(memories)
        assert rec.failed == 0
        assert repo.list_pending_index_sync_jobs() == ()
    finally:
        qdrant.close()
