"""Background worker that resumes durable Dream jobs after failures/restarts."""

from __future__ import annotations

import logging
from threading import Event, Thread

from memory_engine.dreaming.orchestrator import DreamOrchestrator


logger = logging.getLogger(__name__)


class DreamWorker:
    """Poll the SQLite Dream queue and process pending jobs."""

    def __init__(
        self,
        orchestrator: DreamOrchestrator,
        *,
        poll_interval_seconds: float = 5.0,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        self.orchestrator = orchestrator
        self.poll_interval_seconds = poll_interval_seconds
        self._stop_event = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = Thread(
            target=self._run,
            name="memory-dream-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, timeout))
        self._thread = None

    def run_once(self) -> bool:
        """Claim and process one job, returning whether one was available."""
        return self.orchestrator.run_next() is not None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception:
                logger.exception("Dream job failed; it remains queued for retry")
            self._stop_event.wait(self.poll_interval_seconds)
