"""Tests for unified Dream DB atomic completion and stuck-job lease reaper."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from memory_engine.dreaming import (
    DreamEngine,
    DreamJob,
    DreamJobStatus,
    DreamOrchestrator,
    DreamQueue,
    DreamResultStore,
)
from memory_engine.storage import PersistentMemoryService, SQLiteMemoryRepository


def test_unified_dream_db_commits_result_and_job_atomically(tmp_path):
    db_path = tmp_path / "dream.sqlite3"
    repo = SQLiteMemoryRepository(tmp_path / "memories.sqlite3")
    service = PersistentMemoryService(repo)
    queue = DreamQueue(db_path)
    result_store = DreamResultStore(db_path)
    orch = DreamOrchestrator(queue=queue, memory_service=service, result_store=result_store)

    job = queue.enqueue(DreamJob())
    execution = orch.run_next()
    assert execution is not None
    assert execution.job.status == DreamJobStatus.COMPLETED

    loaded = orch.get_execution(job.job_id)
    assert loaded.job.status == DreamJobStatus.COMPLETED


def test_stuck_job_reaper_requeues_then_fails_after_max_attempts(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_DREAM_LEASE_SECONDS", "10")
    db_path = tmp_path / "dream.sqlite3"
    repo = SQLiteMemoryRepository(tmp_path / "memories.sqlite3")
    service = PersistentMemoryService(repo)
    queue = DreamQueue(db_path)
    result_store = DreamResultStore(db_path)
    orch = DreamOrchestrator(queue=queue, memory_service=service, result_store=result_store)

    # Simulate a job stuck in RUNNING from 120 seconds ago at attempt=1
    stale_time = datetime.now(timezone.utc) - timedelta(seconds=120)
    job = queue.enqueue(DreamJob())
    claimed = queue.claim_next(DreamEngine())
    assert claimed is not None
    stale_running = replace(claimed, started_at=stale_time, attempt=1)
    queue.save(stale_running)

    # run_next() reaps the expired lease back to PENDING, then claims & completes it
    execution = orch.run_next()
    assert execution is not None
    assert execution.job.status == DreamJobStatus.COMPLETED
    assert execution.job.attempt == 2

    # If a stuck job already hit max_attempts=3, reaper marks it FAILED
    job2 = queue.enqueue(DreamJob())
    claimed2 = queue.claim_next(DreamEngine())
    assert claimed2 is not None
    exhausted = replace(claimed2, started_at=stale_time, attempt=3)
    queue.save(exhausted)

    reaped = queue.reap_stuck_jobs(lease_timeout_seconds=10, max_attempts=3)
    assert reaped == 1
    assert queue.get(job2.job_id).status == DreamJobStatus.FAILED


def test_slow_reaped_job_cannot_complete_from_stale_attempt(tmp_path):
    import pytest
    from memory_engine.dreaming import DreamResult, StaleDreamAttemptError

    db_path = tmp_path / "dream.sqlite3"
    queue = DreamQueue(db_path)
    result_store = DreamResultStore(db_path)
    engine = DreamEngine()

    queue.enqueue(DreamJob())
    stale_running = queue.claim_next(engine)
    assert stale_running is not None and stale_running.attempt == 1

    # Lease expires -> reaper resets to PENDING, another worker claims attempt=2
    expired = replace(stale_running, started_at=datetime.now(timezone.utc) - timedelta(seconds=600))
    queue.save(expired)
    assert queue.reap_stuck_jobs(lease_timeout_seconds=10, max_attempts=3) == 1

    new_running = queue.claim_next(engine)
    assert new_running is not None and new_running.attempt == 2

    # Slow attempt=1 worker tries to complete -> must be rejected without writing result
    completed_stale = engine.complete_job(
        stale_running,
        DreamResult(job_id=stale_running.job_id),
    )
    with pytest.raises(StaleDreamAttemptError):
        queue.complete_with_result(completed_stale, {"result": {"job_id": stale_running.job_id}})

    assert queue.get(stale_running.job_id).status == DreamJobStatus.RUNNING
    assert queue.get(stale_running.job_id).attempt == 2
    with pytest.raises(KeyError):
        result_store.get(stale_running.job_id)
