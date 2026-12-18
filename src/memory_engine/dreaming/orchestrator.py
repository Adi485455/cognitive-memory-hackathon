"""Orchestrate a complete Dream Engine execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone

from memory_engine.dreaming.candidate_selector import (
    DreamCandidateSelector,
)
from memory_engine.dreaming.consolidation import (
    ConsolidationDecisionEngine,
    ConsolidationResult,
)
from memory_engine.dreaming.discovery import DiscoveryResult
from memory_engine.dreaming.discovery_engine import (
    MemoryDiscoveryEngine,
)
from memory_engine.dreaming.engine import DreamEngine
from memory_engine.dreaming.models import (
    DreamJob,
    DreamJobStatus,
    DreamResult,
)
from memory_engine.dreaming.queue import DreamQueue, StaleDreamAttemptError
from memory_engine.storage.persistent_memory_service import (
    PersistentMemoryService,
)
from memory_engine.storage.index_sync import MemoryGraphIndex
from memory_engine.kernel.ids import MemoryId
from memory_engine.kernel.models import MemoryStatus
from memory_engine.dreaming.result_store import DreamResultStore
from memory_engine.dreaming.serialization import (
    dream_execution_from_dict,
    dream_execution_to_dict,
)


@dataclass(frozen=True, slots=True)
class DreamExecution:
    """Inspectable output of one complete dreaming pass."""

    job: DreamJob
    result: DreamResult
    discovery: DiscoveryResult
    consolidation: ConsolidationResult


class DreamOrchestrator:
    """Coordinate candidate selection, discovery, and decisions.

    The orchestrator proposes consolidation decisions but never applies
    them to canonical memories.
    """

    def __init__(
        self,
        *,
        queue: DreamQueue,
        memory_service: PersistentMemoryService,
        engine: DreamEngine | None = None,
        selector: DreamCandidateSelector | None = None,
        discovery_engine: MemoryDiscoveryEngine | None = None,
        consolidation_engine: ConsolidationDecisionEngine | None = None,
        result_store: DreamResultStore | None = None,
        graph_index: MemoryGraphIndex | None = None,
        auto_consolidate_duplicates: bool = False,
    ) -> None:
        self.queue = queue
        self.memory_service = memory_service
        self.engine = engine or DreamEngine()
        self.selector = selector or DreamCandidateSelector()
        self.discovery_engine = (
            discovery_engine or MemoryDiscoveryEngine()
        )
        self.consolidation_engine = (
            consolidation_engine
            or ConsolidationDecisionEngine(
                minimum_duplicate_similarity=0.85 if auto_consolidate_duplicates else 0.95
            )
        )
        self.result_store = result_store
        self.graph_index = graph_index
        self.auto_consolidate_duplicates = auto_consolidate_duplicates

    def run_next(self) -> DreamExecution | None:
        """Reap expired leases and execute the oldest pending job.

        Returns None when the queue has no pending jobs.

        If execution fails, the job is requeued while attempts remain.
        Once the configured attempt limit is reached, it stays failed.
        The original exception is re-raised so callers can observe errors.
        """
        import os

        lease_seconds = float(os.getenv("MEMORY_DREAM_LEASE_SECONDS", "300"))
        self.queue.reap_stuck_jobs(
            lease_timeout_seconds=lease_seconds,
            max_attempts=self.engine.config.max_attempts,
        )

        running = self.queue.claim_next(self.engine)

        if running is None:
            return None

        try:
            return self._execute(running)
        except StaleDreamAttemptError:
            raise
        except Exception as exc:
            self._record_failure(running, exc)
            raise

    def _execute(self, running: DreamJob) -> DreamExecution:
        """Run the workflow for a job that has already been claimed."""
        memories = self.memory_service.list_memories()

        selected = self.selector.select(memories, running)

        discovery = self.discovery_engine.discover(selected)

        consolidation = self.consolidation_engine.evaluate(discovery)

        relationships_persisted = 0
        auto_merge = self.auto_consolidate_duplicates or (
            "auto_consolidate" in running.trigger_event_ids
        )
        for decision in consolidation.decisions:
            if (
                auto_merge
                and decision.action.value == "merge"
                and decision.confidence >= 0.85
                and len(decision.target_memory_ids) == 2
            ):
                primary_id, dup_id = decision.target_memory_ids
                try:
                    primary = self.memory_service.get(MemoryId(value=primary_id))
                    duplicate = self.memory_service.get(MemoryId(value=dup_id))
                except (KeyError, ValueError):
                    continue
                if (
                    primary.status != MemoryStatus.ACTIVE
                    or duplicate.status != MemoryStatus.ACTIVE
                    or primary.scope != duplicate.scope
                ):
                    continue
                merged_evidence = tuple(
                    dict.fromkeys((*primary.evidence_ids, *duplicate.evidence_ids))
                )
                self.memory_service.reinforce(
                    primary.memory_id,
                    expected_version=primary.version,
                    evidence_ids=merged_evidence,
                    confidence=max(primary.confidence, duplicate.confidence),
                )
                self.memory_service.archive(
                    duplicate.memory_id,
                    expected_version=duplicate.version,
                )
                relationships_persisted += 1
                decision.metadata["mutation_applied"] = True
                continue

            if (
                decision.action.value != "create_relation"
                or decision.requires_review
                or not decision.metadata.get("auto_persistable")
                or self.graph_index is None
            ):
                continue
            first_id, second_id = decision.target_memory_ids
            try:
                first = self.memory_service.get(MemoryId(value=first_id))
                second = self.memory_service.get(MemoryId(value=second_id))
            except (KeyError, ValueError):
                continue
            if (
                first.status != MemoryStatus.ACTIVE
                or second.status != MemoryStatus.ACTIVE
                or first.scope != second.scope
            ):
                continue
            reason = decision.metadata.get("discovery_reason", "")
            try:
                relationship = self.memory_service.record_dream_relationship(
                    first_id,
                    second_id,
                    relation_type=decision.metadata["relation_type"],
                    confidence=decision.confidence,
                    reason=reason,
                )
            except RuntimeError:
                # Compatibility for non-SQLite test and prototype repositories.
                relationship = {
                    "relationship_id": None,
                    "evidence_ids": sorted({
                        str(evidence_id)
                        for memory in (first, second)
                        for evidence_id in memory.evidence_ids
                    }),
                }
            self.graph_index.upsert_memory_relationship(
                first_id,
                second_id,
                relation_type=decision.metadata["relation_type"],
                confidence=decision.confidence,
                status="active",
                reason=reason,
                evidence_ids=relationship["evidence_ids"],
                relationship_id=relationship["relationship_id"],
            )
            relationships_persisted += 1
            decision.metadata["mutation_applied"] = True

        completed_at = datetime.now(timezone.utc)
        started_at = running.started_at or running.created_at

        result = DreamResult(
            job_id=running.job_id,
            examined_memory_ids=discovery.examined_memory_ids,
            discovered_relationships=len(
                discovery.relationship_candidates
            ),
            duplicate_candidates=len(
                discovery.duplicate_candidates
            ),
            conflict_candidates=len(
                discovery.conflict_candidates
            ),
            mutations_applied=relationships_persisted,
            warnings=discovery.warnings,
            started_at=started_at,
            completed_at=completed_at,
        )
        
        completed = self.engine.complete_job(running, result)

        execution = DreamExecution(
            job=completed,
            result=result,
            discovery=discovery,
            consolidation=consolidation,
        )

        # Persist the report and completed job atomically when sharing one SQLite DB.
        if self.result_store is not None:
            payload = dream_execution_to_dict(
                execution.result,
                execution.discovery,
                execution.consolidation,
            )
            same_db = (
                self.result_store.database_path == self.queue.database_path
                and self.queue.database_path != ":memory:"
            )
            if same_db:
                self.queue.complete_with_result(completed, payload)
            else:
                self.result_store.save(completed.job_id, payload)
                self.queue.save(completed)
        else:
            self.queue.save(completed)

        return execution

    def _record_failure(
        self,
        running: DreamJob,
        error: Exception,
    ) -> None:
        """Persist failure and requeue if attempts remain."""
        failed = self.engine.fail_job(
            running,
            str(error) or type(error).__name__,
        )

        max_attempts = self.engine.config.max_attempts

        if running.attempt < max_attempts:
            # Requeue without resetting the attempt count. The next claim
            # increments it, allowing the engine to enforce the limit.
            pending = replace(
                failed,
                status=DreamJobStatus.PENDING,
                started_at=None,
                completed_at=None,
            )
            self.queue.save(pending)
        else:
            self.queue.save(failed)

    def get_execution(self, job_id: str) -> DreamExecution:
        """Retrieve a previously persisted execution report."""
        if self.result_store is None:
            raise RuntimeError(
                "A DreamResultStore is required to retrieve execution reports"
            )

        payload = self.result_store.get(job_id)

        result, discovery, consolidation = dream_execution_from_dict(payload)

        job = self.queue.get(job_id)

        return DreamExecution(
            job=job,
            result=result,
            discovery=discovery,
            consolidation=consolidation,
        )
