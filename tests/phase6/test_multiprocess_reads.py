"""Two-process test verifying Process B reads Process A's SQLite writes immediately."""

import multiprocessing
from pathlib import Path

from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.kernel.ids import MemoryId
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


def _writer_proc(db_dir: str, out_q) -> None:
    root = Path(db_dir)
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    ev = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"), sqlite_repository=repo)
    service = PersistentMemoryService(repo)
    orch = MemoryOrchestrator(service, ev)
    res = orch.process("Written by Process A", source="proc-a", scope="shared")
    assert res.memory is not None
    out_q.put(str(res.memory.memory_id))


def test_two_processes_process_b_reads_process_a_write_immediately(tmp_path):
    root = tmp_path / "mp_reads"
    root.mkdir(parents=True, exist_ok=True)
    # Process B initializes PersistentMemoryService BEFORE Process A writes
    repo_b = SQLiteMemoryRepository(root / "memories.sqlite3")
    service_b = PersistentMemoryService(repo_b)
    assert service_b.list_memories() == ()

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc_a = ctx.Process(target=_writer_proc, args=(str(root), q))
    proc_a.start()
    mid = q.get(timeout=15)
    proc_a.join(timeout=10)
    assert proc_a.exitcode == 0

    # Process B's already-instantiated service reads directly from SQLite and sees it immediately
    got = service_b.get(MemoryId(value=mid))
    assert got.content == "Written by Process A"
    assert len(service_b.list_memories()) == 1
