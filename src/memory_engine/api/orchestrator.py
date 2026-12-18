"""Coordinate experience ingestion, extraction, decisions, and canonical storage."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from memory_engine.decision.jev import JEV, JEVAction, JEVDecision
from memory_engine.formation.candidate import CandidateBuilder
from memory_engine.formation.extractor import (
    EntityExtractor,
    EpisodeSegmenter,
    TemporalExtractor,
)
from memory_engine.formation.ingestion import ExperienceIngestor
from memory_engine.kernel.ids import EntityId, MemoryId
from memory_engine.kernel.models import Entity, Memory, MemoryStatus
from memory_engine.storage.canonical_repository import DuplicateMemoryError
from memory_engine.storage.evidence_registry import EvidenceRegistry
from memory_engine.storage.persistent_memory_service import (
    PersistentMemoryService,
)


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    """Outcome of processing one incoming experience."""

    event_id: str
    action: str
    reason: str
    confidence: float
    requires_review: bool
    memory: Memory | None = None
    evidence_id: str | None = None
    extracted_entities: tuple[Entity, ...] = ()


@dataclass(frozen=True, slots=True)
class ConversationIngestionResult:
    """Outcome of segmenting and storing a multi-turn conversation."""

    scope: str
    episode_count: int
    memories_created: int
    entities_extracted: tuple[Entity, ...] = field(default_factory=tuple)
    episodes: tuple[dict[str, Any], ...] = field(default_factory=tuple)


class MemoryOrchestrator:
    """Coordinate formation, extraction, JEV evaluation, and canonical persistence."""

    def __init__(
        self,
        memory_service: PersistentMemoryService,
        evidence_registry: EvidenceRegistry,
        ingestor: ExperienceIngestor | None = None,
        candidate_builder: CandidateBuilder | None = None,
        jev: JEV | None = None,
        entity_extractor: EntityExtractor | None = None,
        temporal_extractor: TemporalExtractor | None = None,
        episode_segmenter: EpisodeSegmenter | None = None,
    ) -> None:
        self.memory_service = memory_service
        self.evidence_registry = evidence_registry
        self.ingestor = ingestor or ExperienceIngestor()
        self.candidate_builder = candidate_builder or CandidateBuilder()
        self.jev = jev or JEV()
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.temporal_extractor = temporal_extractor or TemporalExtractor()
        self.episode_segmenter = episode_segmenter or EpisodeSegmenter(
            entity_extractor=self.entity_extractor,
            temporal_extractor=self.temporal_extractor,
        )

    def _persist_entities(self, entities: tuple[Entity, ...]) -> None:
        """Persist extracted entities to SQLite and GraphIndex if available."""
        if not entities:
            return
        upsert_repo = getattr(self.memory_service.repository, "upsert_entity", None)
        synchronizer = getattr(self.memory_service, "index_synchronizer", None)
        graph_index = synchronizer.graph_index if synchronizer is not None else None
        for entity in entities:
            if upsert_repo is not None:
                try:
                    upsert_repo(entity)
                except Exception:
                    pass
            if graph_index is not None:
                try:
                    graph_index.upsert_entity(entity)
                except Exception:
                    pass

    def _candidate_existing_memories(self, content: str, scope: str) -> tuple[Memory, ...]:
        """Fetch existing active memories in scope, using vector pre-filter when indexed."""
        synchronizer = getattr(self.memory_service, "index_synchronizer", None)
        vector_index = synchronizer.vector_index if synchronizer is not None else None
        if vector_index is not None:
            try:
                hits = vector_index.search(content, scope=scope, limit=25)
                found: list[Memory] = []
                for hit in hits:
                    mid = hit.get("memory_id")
                    if not mid:
                        continue
                    try:
                        mem = self.memory_service.get(MemoryId(value=str(mid)))
                        if mem.scope == scope:
                            found.append(mem)
                    except (KeyError, ValueError):
                        continue
                if found:
                    return tuple(found)
            except Exception:
                pass

        return tuple(
            memory
            for memory in self.memory_service.list_memories()
            if memory.scope == scope
        )

    def process(
        self,
        content: str,
        *,
        source: str = "conversation",
        scope: str = "user",
        memory_type=None,
        importance: float = 0.5,
        confidence: float = 0.7,
        metadata: dict[str, Any] | None = None,
        entity_ids: tuple[EntityId, ...] = (),
        auto_extract: bool = True,
        valid_from: datetime | None = None,
        valid_until: datetime | None = None,
    ) -> OrchestrationResult:
        """Process an experience and store it only when JEV permits."""
        from memory_engine.kernel.models import MemoryType

        extracted_entities: tuple[Entity, ...] = ()
        temporal_bounds = self.temporal_extractor.extract(content) if auto_extract else None
        if auto_extract and not entity_ids:
            extracted_entities = self.entity_extractor.extract(content, scope=scope)
            entity_ids = tuple(e.entity_id for e in extracted_entities)

        selected_type = memory_type or (
            temporal_bounds.memory_type_hint if temporal_bounds and temporal_bounds.memory_type_hint else MemoryType.SEMANTIC
        )

        event = self.ingestor.ingest(
            content,
            source=source,
            scope=scope,
            metadata=metadata,
        )

        candidate = self.candidate_builder.build(
            event,
            memory_type=selected_type,
            importance=importance,
            confidence=confidence,
            entity_ids=entity_ids,
        )

        existing_memories = self._candidate_existing_memories(candidate.content, candidate.scope)

        decision: JEVDecision = self.jev.evaluate(
            candidate,
            existing_memories,
        )

        if decision.requires_review or decision.action in {
            JEVAction.IGNORE,
            JEVAction.CONFLICT,
            JEVAction.UNCERTAIN,
            JEVAction.ESCALATE,
            JEVAction.ARCHIVE,
            JEVAction.DECAY,
        }:
            return OrchestrationResult(
                event_id=event.event_id,
                action=decision.action.value,
                reason=decision.reason,
                confidence=decision.confidence,
                requires_review=decision.requires_review,
                extracted_entities=extracted_entities,
            )

        targets = self._validated_targets(decision, existing_memories, candidate.scope)
        if decision.action in {JEVAction.UPDATE, JEVAction.MERGE, JEVAction.SUPERSEDE, JEVAction.REINFORCE} and not targets:
            return OrchestrationResult(
                event_id=event.event_id,
                action=JEVAction.ESCALATE.value,
                reason="JEV selected a mutation without a valid active target; review is required.",
                confidence=decision.confidence,
                requires_review=True,
                extracted_entities=extracted_entities,
            )

        use_atomic_sqlite_evidence = (
            getattr(self.memory_service, "_sqlite_mode", False)
            and hasattr(self.evidence_registry, "prepare")
        )
        if use_atomic_sqlite_evidence:
            if getattr(self.evidence_registry, "sqlite_repository", None) is None:
                self.evidence_registry.sqlite_repository = self.memory_service.repository
            evidence = self.evidence_registry.prepare(
                candidate.content.encode("utf-8"),
                source=candidate.source,
                metadata={
                    **candidate.metadata,
                    "scope": candidate.scope,
                    "source_event_id": candidate.source_event_id,
                },
            )
            atomic_ev = evidence
        else:
            evidence = self.evidence_registry.register(
                candidate.content.encode("utf-8"),
                source=candidate.source,
                metadata={
                    **candidate.metadata,
                    "scope": candidate.scope,
                    "source_event_id": candidate.source_event_id,
                },
            )
            atomic_ev = None

        self._persist_entities(extracted_entities)

        primary = targets[0] if targets else None
        if decision.action in {JEVAction.UPDATE, JEVAction.MERGE, JEVAction.REINFORCE}:
            assert primary is not None
            updated_content = primary.content if decision.action == JEVAction.REINFORCE else candidate.content
            evidence_ids = tuple(dict.fromkeys((*primary.evidence_ids, evidence.evidence_id)))
            if decision.action == JEVAction.REINFORCE:
                stored_memory = self.memory_service.reinforce(
                    primary.memory_id,
                    expected_version=primary.version,
                    evidence_ids=evidence_ids,
                    confidence=max(primary.confidence, candidate.confidence),
                    evidence=atomic_ev,
                )
            else:
                stored_memory = self.memory_service.update(
                    primary.memory_id,
                    expected_version=primary.version,
                    content=updated_content,
                    evidence_ids=evidence_ids,
                    importance=max(primary.importance, candidate.importance),
                    confidence=max(primary.confidence, candidate.confidence),
                    metadata={**primary.metadata, **candidate.metadata, "last_jev_action": decision.action.value, "source_event_id": candidate.source_event_id},
                    evidence=atomic_ev,
                )
            return OrchestrationResult(
                event_id=event.event_id,
                action=decision.action.value,
                reason=decision.reason,
                confidence=decision.confidence,
                requires_review=False,
                memory=stored_memory,
                evidence_id=str(evidence.evidence_id),
                extracted_entities=extracted_entities,
            )

        supersedes = (primary.memory_id,) if primary is not None and decision.action == JEVAction.SUPERSEDE else ()
        resolved_valid_from = (
            valid_from
            if valid_from is not None
            else (temporal_bounds.valid_from if temporal_bounds else None)
        )
        resolved_valid_until = (
            valid_until
            if valid_until is not None
            else (temporal_bounds.valid_until if temporal_bounds else None)
        )
        memory = Memory(
            memory_id=MemoryId.new(),
            content=candidate.content,
            memory_type=candidate.memory_type,
            evidence_ids=(evidence.evidence_id,),
            valid_from=resolved_valid_from,
            valid_until=resolved_valid_until,
            importance=candidate.importance,
            confidence=candidate.confidence,
            scope=candidate.scope,
            entity_ids=entity_ids,
            supersedes=supersedes,
            metadata={
                **candidate.metadata,
                "source": candidate.source,
                "source_event_id": candidate.source_event_id,
                "evidence_content_hash": evidence.content_hash,
                "entity_names": [e.name for e in extracted_entities],
            },
        )

        try:
            if primary is not None and decision.action == JEVAction.SUPERSEDE:
                stored_memory = self.memory_service.create_superseding(
                    memory,
                    primary.memory_id,
                    expected_version=primary.version,
                    evidence=atomic_ev,
                )
            else:
                stored_memory = self.memory_service.create(memory, evidence=atomic_ev)
        except DuplicateMemoryError:
            return OrchestrationResult(
                event_id=event.event_id,
                action=JEVAction.IGNORE.value,
                reason="An equivalent active memory already exists.",
                confidence=1.0,
                requires_review=False,
                extracted_entities=extracted_entities,
            )

        if decision.action == JEVAction.CREATE_RELATION:
            for target in targets:
                if target.memory_id == stored_memory.memory_id:
                    continue
                try:
                    self.memory_service.record_dream_relationship(
                        str(stored_memory.memory_id),
                        str(target.memory_id),
                        relation_type=str((decision.metadata or {}).get("relation_type", "RELATED_TO")),
                        confidence=decision.confidence,
                        reason=decision.reason,
                    )
                except RuntimeError:
                    pass

        return OrchestrationResult(
            event_id=event.event_id,
            action=decision.action.value,
            reason=decision.reason,
            confidence=decision.confidence,
            requires_review=False,
            memory=stored_memory,
            evidence_id=str(evidence.evidence_id),
            extracted_entities=extracted_entities,
        )

    def process_conversation(
        self,
        conversation_text: str,
        *,
        scope: str = "user",
        source: str = "conversation",
        max_turns_per_episode: int = 2,
    ) -> ConversationIngestionResult:
        """Divide a conversation into episodes, extract entities, and store memories."""
        drafts = self.episode_segmenter.segment(
            conversation_text,
            scope=scope,
            max_turns_per_episode=max_turns_per_episode,
        )
        all_entities: dict[str, Entity] = {}
        episode_summaries: list[dict[str, Any]] = []
        memories_created = 0

        for draft in drafts:
            for ent in draft.entities:
                all_entities[str(ent.entity_id)] = ent
            self._persist_entities(draft.entities)
            res = self.process(
                draft.content,
                source=source,
                scope=scope,
                memory_type=draft.memory_type,
                importance=draft.importance,
                confidence=draft.confidence,
                metadata=dict(draft.metadata),
                entity_ids=tuple(e.entity_id for e in draft.entities),
                auto_extract=False,
                valid_from=draft.valid_from,
                valid_until=draft.valid_until,
            )
            if res.memory is not None:
                memories_created += 1
            episode_summaries.append(
                {
                    "episode_index": draft.episode_index,
                    "title": draft.title,
                    "memory_type": draft.memory_type.value,
                    "action": res.action,
                    "memory_id": str(res.memory.memory_id) if res.memory else None,
                    "entities": [{"entity_id": str(e.entity_id), "name": e.name, "type": e.entity_type} for e in draft.entities],
                }
            )

        return ConversationIngestionResult(
            scope=scope,
            episode_count=len(drafts),
            memories_created=memories_created,
            entities_extracted=tuple(all_entities.values()),
            episodes=tuple(episode_summaries),
        )

    @staticmethod
    def _validated_targets(decision, existing_memories, scope: str) -> tuple[Memory, ...]:
        """Resolve JEV targets against the current active, same-scope snapshot."""
        requested = set(decision.target_memory_ids)
        if decision.matched_memory_id:
            requested.add(decision.matched_memory_id)
        return tuple(
            memory for memory in existing_memories
            if str(memory.memory_id) in requested
            and memory.scope == scope
            and memory.status == MemoryStatus.ACTIVE
        )
