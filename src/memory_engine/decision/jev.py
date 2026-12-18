"""Structured decision contract for memory formation and evolution.

JEV recommends an action. The Memory Manager remains responsible for
validating and applying mutations to canonical memory.
"""

from dataclasses import dataclass
from enum import Enum

from memory_engine.formation.candidate import CandidateMemory
from memory_engine.kernel.models import Memory, MemoryStatus


class JEVAction(str, Enum):
    """Supported memory decision types."""

    STORE = "store"
    IGNORE = "ignore"
    UPDATE = "update"
    MERGE = "merge"
    SUPERSEDE = "supersede"
    REINFORCE = "reinforce"
    CONFLICT = "conflict"
    CREATE_RELATION = "create_relation"
    UNCERTAIN = "uncertain"
    ESCALATE = "escalate"

    # Memory evolution actions.
    ARCHIVE = "archive"
    DECAY = "decay"


@dataclass(frozen=True, slots=True)
class JEVDecision:
    """A structured recommendation for a memory candidate.

    Attributes:
        action: Recommended operation.
        reason: Human-readable explanation.
        matched_memory_id: Primary target, if applicable.
        target_memory_ids: All existing memories involved in the decision.
        confidence: Confidence in the recommendation, between 0 and 1.
        requires_review: Whether further reasoning or human review is needed.
        metadata: Additional structured decision information.
    """

    action: JEVAction
    reason: str
    matched_memory_id: str | None = None
    target_memory_ids: tuple[str, ...] = ()
    confidence: float = 1.0
    requires_review: bool = False
    metadata: dict[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("Decision reason cannot be empty")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Decision confidence must be between 0 and 1")

        if (
            self.matched_memory_id is not None
            and not self.matched_memory_id.strip()
        ):
            raise ValueError("Matched memory ID cannot be empty")

        if any(not memory_id.strip() for memory_id in self.target_memory_ids):
            raise ValueError("Target memory IDs cannot be empty")

        if (
            self.matched_memory_id is not None
            and self.target_memory_ids
            and self.matched_memory_id not in self.target_memory_ids
        ):
            raise ValueError(
                "Matched memory ID must be included in target memory IDs"
            )

        # Avoid exposing mutable metadata owned by the caller.
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


class JEV:
    """Apply conservative deterministic rules to memory candidates.

    Rules are deliberately deterministic and conservative. Mutations name
    their canonical targets; ambiguous or contradictory facts require review.
    """

    LOW_CONFIDENCE_THRESHOLD = 0.3

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize text for conservative exact-match detection."""
        return " ".join(text.casefold().split())

    @staticmethod
    def _tokens(text: str) -> set[str]:
        import re

        ignored = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "and", "for", "in", "on", "i", "my", "user", "that", "it"}
        return {word for word in re.findall(r"[a-z0-9+#.]+", text.casefold()) if len(word) > 1 and word not in ignored}

    def evaluate(
        self,
        candidate: CandidateMemory,
        existing_memories: tuple[Memory, ...],
    ) -> JEVDecision:
        """Recommend an action without mutating canonical memory."""

        if candidate.confidence < self.LOW_CONFIDENCE_THRESHOLD:
            return JEVDecision(
                action=JEVAction.UNCERTAIN,
                reason="Candidate confidence is too low for automatic storage.",
                confidence=candidate.confidence,
                requires_review=True,
                metadata={"rule": "low_candidate_confidence"},
            )

        normalized_candidate = self._normalize(candidate.content)
        active: list[Memory] = []
        for memory in existing_memories:
            if memory.status != MemoryStatus.ACTIVE:
                continue

            if memory.scope != candidate.scope:
                continue

            if self._normalize(memory.content) == normalized_candidate:
                memory_id = str(memory.memory_id)

                return JEVDecision(
                    action=JEVAction.IGNORE,
                    reason="An equivalent active memory already exists.",
                    matched_memory_id=memory_id,
                    target_memory_ids=(memory_id,),
                    confidence=1.0,
                    metadata={"rule": "normalized_exact_match"},
                )

            active.append(memory)

        candidate_tokens = self._tokens(candidate.content)
        correction_markers = ("actually", "correction", "i meant", "to clarify", "updated to")
        supersede_markers = ("now", "no longer", "instead", "switched to", "replaced", "currently")
        contradiction_markers = (" not ", "don't", "doesn't", "never", "no longer")

        ranked: list[tuple[float, Memory]] = []
        for memory in active:
            old_tokens = self._tokens(memory.content)
            union = candidate_tokens | old_tokens
            score = len(candidate_tokens & old_tokens) / len(union) if union else 0.0
            if score >= 0.20:
                ranked.append((score, memory))
        ranked.sort(key=lambda item: item[0], reverse=True)

        if ranked:
            score, target = ranked[0]
            target_id = str(target.memory_id)
            text = normalized_candidate
            explicit_correction = any(marker in text for marker in correction_markers)
            explicit_change = any(marker in text for marker in supersede_markers)
            contradiction = any(marker in f" {text} " for marker in contradiction_markers)

            if explicit_correction and score >= 0.20:
                return JEVDecision(JEVAction.UPDATE, "The experience explicitly corrects an existing memory.", target_id, (target_id,), candidate.confidence, metadata={"rule": "explicit_correction"})
            if explicit_change and score >= 0.20:
                return JEVDecision(JEVAction.SUPERSEDE, "The experience explicitly describes a change to an existing fact.", target_id, (target_id,), candidate.confidence, metadata={"rule": "explicit_temporal_change"})
            if contradiction and score >= 0.25:
                return JEVDecision(JEVAction.CONFLICT, "The experience may contradict an existing memory; review is required.", target_id, (target_id,), candidate.confidence, True, {"rule": "possible_contradiction"})
            if score >= 0.70 and len(candidate_tokens) > len(self._tokens(target.content)):
                return JEVDecision(JEVAction.MERGE, "The experience adds detail to a closely matching memory.", target_id, (target_id,), candidate.confidence, metadata={"rule": "overlapping_detail"})
            if score >= 0.50:
                return JEVDecision(JEVAction.REINFORCE, "The experience provides additional support for a closely related memory.", target_id, (target_id,), candidate.confidence, metadata={"rule": "related_support"})

        shared_entities = set(candidate.entity_ids)
        related = [memory for memory in active if shared_entities.intersection(memory.entity_ids)]
        if related:
            ids = tuple(str(memory.memory_id) for memory in related[:5])
            return JEVDecision(JEVAction.CREATE_RELATION, "The candidate shares identified entities with existing memories.", ids[0], ids, candidate.confidence, metadata={"rule": "shared_entity_ids", "relation_type": "RELATED_TO"})

        return JEVDecision(
            action=JEVAction.STORE,
            reason="No equivalent active memory was found.",
            confidence=candidate.confidence,
            metadata={"rule": "no_confident_match"},
        )
