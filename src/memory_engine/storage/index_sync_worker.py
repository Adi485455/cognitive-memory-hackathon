"""Background retry worker for durable derived-index synchronization jobs."""

from __future__ import annotations

import logging
import time
from threading import Event, Thread

from memory_engine.storage.index_sync import IndexSynchronizer


logger = logging.getLogger(__name__)


class IndexSyncWorker:
    """Poll the SQLite outbox and retry failed index writes until stopped."""

    def __init__(
        self,
        synchronizer: IndexSynchronizer,
        *,
        poll_interval_seconds: float = 2.0,
        reconcile_interval_seconds: float = 60.0,
    ) -> None:
        if poll_interval_seconds <= 0 or reconcile_interval_seconds <= 0:
            raise ValueError("worker intervals must be positive")
        self.synchronizer = synchronizer
        self.poll_interval_seconds = poll_interval_seconds
        self.reconcile_interval_seconds = reconcile_interval_seconds
        self._stop_event = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        """Start one daemon worker; repeated starts are harmless."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = Thread(
            target=self._run,
            name="memory-index-sync",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal shutdown and wait briefly for an in-flight sync to finish."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, timeout))
        self._thread = None

    def run_once(self) -> int:
        """Process eligible jobs and return the number attempted."""
        result = self.synchronizer.process_pending()
        return result.total

    def _run(self) -> None:
        last_reconcile = time.monotonic()
        while not self._stop_event.is_set():
            try:
                self.run_once()
                now = time.monotonic()
                if now - last_reconcile >= self.reconcile_interval_seconds:
                    self.synchronizer.reconcile()
                    last_reconcile = now
            except Exception:
                logger.exception("Index synchronization retry pass failed")
            self._stop_event.wait(self.poll_interval_seconds)
