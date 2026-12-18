"""Concurrency tests (threads & OS processes) for duplicate memory prevention."""

from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from pathlib import Path

from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


def _process_worker(db_dir: str, barrier, queue, content: str, scope: str) -> None:
    root = Path(db_dir)
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    obj = ObjectStore(root / "objects")
    ev = EvidenceRegistry(root / "evidence", obj, sqlite_repository=repo)
    service = PersistentMemoryService(repo)
    orch = MemoryOrchestrator(service, ev)
    barrier.wait(timeout=10)
    res = orch.process(content, source="mp-worker", scope=scope)
    queue.put(res.action)


def test_concurrent_threads_create_only_one_active_memory(tmp_path):
    root = tmp_path / "threads_dedup"
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    obj = ObjectStore(root / "objects")
    ev = EvidenceRegistry(root / "evidence", obj, sqlite_repository=repo)
    service = PersistentMemoryService(repo)

    def run_one(_: int) -> str:
        orch = MemoryOrchestrator(service, ev)
        return orch.process("  User   prefers   Python! ", source="thread", scope="team-x").action

    with ThreadPoolExecutor(max_workers=8) as pool:
        actions = list(pool.map(run_one, range(8)))

    assert actions.count("store") == 1
    assert actions.count("ignore") == 7
    assert len(repo.list_memories()) == 1


def test_concurrent_processes_create_only_one_active_memory(tmp_path):
    root = tmp_path / "mp_dedup"
    root.mkdir(parents=True, exist_ok=True)
    SQLiteMemoryRepository(root / "memories.sqlite3")

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_process_worker,
            args=(str(root), barrier, queue, "Project Orion uses FalkorDB.", "mp-scope"),
        )
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0

    actions = [queue.get(timeout=5) for _ in range(4)]
    assert actions.count("store") == 1
    assert actions.count("ignore") == 3
    repo = SQLiteMemoryRepository(root / "memories.sqlite3")
    assert len(repo.list_memories()) == 1
