from memory_engine.dreaming.worker import DreamWorker


class FakeOrchestrator:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = 0

    def run_next(self):
        self.calls += 1
        return next(self.results)


def test_worker_processes_queued_job_once():
    orchestrator = FakeOrchestrator([object()])
    worker = DreamWorker(orchestrator)

    assert worker.run_once() is True
    assert orchestrator.calls == 1


def test_worker_reports_empty_queue():
    orchestrator = FakeOrchestrator([None])
    worker = DreamWorker(orchestrator)

    assert worker.run_once() is False
    assert orchestrator.calls == 1
