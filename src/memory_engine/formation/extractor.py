"""Entity, temporal, and episode extraction for cognitive memory formation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_URL, uuid5

from memory_engine.kernel.ids import EntityId
from memory_engine.kernel.models import Entity, MemoryType


@dataclass(frozen=True, slots=True)
class TemporalBounds:
    """Extracted temporal validity window and memory type hint."""

    valid_from: datetime | None = None
    valid_until: datetime | None = None
    memory_type_hint: MemoryType | None = None


@dataclass(frozen=True, slots=True)
class EpisodeDraft:
    """A coherent episode segmented from a multi-turn conversation."""

    episode_index: int
    title: str
    content: str
    memory_type: MemoryType
    entities: tuple[Entity, ...] = ()
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    importance: float = 0.6
    confidence: float = 0.8
    speakers: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)


class EntityExtractor:
    """Deterministic entity extractor producing stable UUIDv5 EntityIds."""

    KNOWN_TECH_ENTITIES: dict[str, str] = {
        "python": "technology",
        "fastapi": "technology",
        "qdrant": "technology",
        "falkordb": "technology",
        "neo4j": "technology",
        "sqlite": "technology",
        "postgresql": "technology",
        "postgres": "technology",
        "redis": "technology",
        "docker": "technology",
        "kubernetes": "technology",
        "react": "technology",
        "typescript": "technology",
        "langchain": "technology",
        "langgraph": "technology",
        "gemini": "technology",
        "openai": "technology",
        "pytorch": "technology",
        "rust": "technology",
        "go": "technology",
        "aws": "organization",
        "gcp": "organization",
        "google": "organization",
        "anthropic": "organization",
    }

    STOP_PROPER = {
        "The", "This", "That", "These", "Those", "User", "Assistant",
        "System", "Human", "AI", "I", "We", "They", "He", "She", "It",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday", "January", "February", "March", "April",
        "May", "June", "July", "August", "September", "October",
        "November", "December", "Yes", "No", "Okay", "Sure", "Actually",
        "Currently", "Now", "Also", "However", "Please", "Thanks",
    }

    @staticmethod
    def deterministic_entity_id(name: str, scope: str = "user") -> EntityId:
        """Generate a stable UUIDv5 EntityId for a normalized entity name."""
        normalized = " ".join(name.casefold().split())
        return EntityId(
            value=str(uuid5(NAMESPACE_URL, f"cognitive-entity:{scope}:{normalized}"))
        )

    def extract(self, text: str, *, scope: str = "user") -> tuple[Entity, ...]:
        """Extract canonical Entity objects from raw text."""
        found: dict[str, Entity] = {}

        # 1. Known technology / organization keywords (case-insensitive)
        lower_tokens = set(re.findall(r"[a-z0-9+#.-]+", text.casefold()))
        for keyword, entity_type in self.KNOWN_TECH_ENTITIES.items():
            if keyword in lower_tokens:
                display = keyword.upper() if keyword in {"aws", "gcp", "ai"} else keyword.capitalize()
                if keyword == "fastapi":
                    display = "FastAPI"
                elif keyword == "falkordb":
                    display = "FalkorDB"
                elif keyword == "postgresql":
                    display = "PostgreSQL"
                elif keyword == "qdrant":
                    display = "Qdrant"
                elif keyword == "sqlite":
                    display = "SQLite"
                eid = self.deterministic_entity_id(display, scope=scope)
                found[str(eid)] = Entity(
                    entity_id=eid,
                    name=display,
                    entity_type=entity_type,
                    scope=scope,
                    aliases=(keyword,),
                )

        # 2. Multi-word capitalized phrases (e.g. "Project Orion", "Aditya Sharma")
        for match in re.finditer(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)+)\b", text):
            phrase = match.group(1).strip()
            parts = phrase.split()
            if all(p in self.STOP_PROPER for p in parts):
                continue
            entity_type = "project" if parts[0].lower() in {"project", "team", "app", "service"} else "entity"
            eid = self.deterministic_entity_id(phrase, scope=scope)
            found.setdefault(
                str(eid),
                Entity(
                    entity_id=eid,
                    name=phrase,
                    entity_type=entity_type,
                    scope=scope,
                ),
            )

        # 3. Single capitalized proper nouns not at sentence start (e.g. "working with Alice on Atlas")
        for match in re.finditer(r"(?<=[a-z,;:]\s)([A-Z][a-zA-Z0-9]{2,})\b", text):
            word = match.group(1).strip()
            if word in self.STOP_PROPER:
                continue
            eid = self.deterministic_entity_id(word, scope=scope)
            found.setdefault(
                str(eid),
                Entity(
                    entity_id=eid,
                    name=word,
                    entity_type="concept",
                    scope=scope,
                ),
            )

        return tuple(found.values())


class TemporalExtractor:
    """Extract temporal bounds and MemoryType hints from text."""

    PREFERENCE_MARKERS = ("prefer", "prefers", "favorite", "favourite", "like ", "likes ", "love ", "hate ", "dislike")
    PROCEDURAL_MARKERS = ("how to", "step 1", "steps:", "workflow", "run `", "command", "deploy by", "always run")
    TEMPORAL_MARKERS = ("currently", "now ", "until ", "since ", "deadline", "next week", "yesterday", "today", "in 202")
    EPISODIC_MARKERS = ("met with", "deployed", "had a meeting", "discussed", "happened", "yesterday", "last week")
    REFLECTIVE_MARKERS = ("learned that", "lesson:", "retrospective", "insight:", "pattern:", "takeaway")

    def extract(
        self,
        text: str,
        *,
        reference_time: datetime | None = None,
    ) -> TemporalBounds:
        """Infer valid_from, valid_until, and MemoryType from text."""
        now = reference_time or datetime.now(timezone.utc)
        lower = f" {text.casefold()} "

        valid_from: datetime | None = None
        valid_until: datetime | None = None

        if any(m in lower for m in (" currently ", " now ", " switched to ", " starting today ")):
            valid_from = now
        elif " yesterday " in lower:
            valid_from = now - timedelta(days=1)
        elif " last week " in lower:
            valid_from = now - timedelta(days=7)

        if " next week " in lower:
            valid_until = now + timedelta(days=7)
        elif " tomorrow " in lower:
            valid_until = now + timedelta(days=1)

        # Explicit year mention e.g. "in 2026"
        year_match = re.search(r"\b(20\d{2})\b", text)
        if year_match and valid_from is None:
            year = int(year_match.group(1))
            valid_from = datetime(year, 1, 1, tzinfo=timezone.utc)

        memory_type: MemoryType | None = None
        if any(m in lower for m in self.REFLECTIVE_MARKERS):
            memory_type = MemoryType.REFLECTIVE
        elif any(m in lower for m in self.PREFERENCE_MARKERS):
            memory_type = MemoryType.PREFERENCE
        elif any(m in lower for m in self.PROCEDURAL_MARKERS):
            memory_type = MemoryType.PROCEDURAL
        elif any(m in lower for m in self.EPISODIC_MARKERS):
            memory_type = MemoryType.EPISODIC
        elif any(m in lower for m in self.TEMPORAL_MARKERS):
            memory_type = MemoryType.TEMPORAL

        return TemporalBounds(
            valid_from=valid_from,
            valid_until=valid_until,
            memory_type_hint=memory_type,
        )


class EpisodeSegmenter:
    """Divide raw multi-turn conversations into coherent episodes, memories, and entities."""

    TURN_PATTERN = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _-]{0,24})\s*:\s*(.+)$")

    def __init__(
        self,
        entity_extractor: EntityExtractor | None = None,
        temporal_extractor: TemporalExtractor | None = None,
    ) -> None:
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.temporal_extractor = temporal_extractor or TemporalExtractor()

    def segment(
        self,
        conversation_text: str,
        *,
        scope: str = "user",
        max_turns_per_episode: int = 2,
    ) -> list[EpisodeDraft]:
        """Segment a conversation transcript into EpisodeDraft objects."""
        lines = [line.strip() for line in conversation_text.splitlines() if line.strip()]
        if not lines:
            return []

        turns: list[tuple[str, str]] = []
        for line in lines:
            match = self.TURN_PATTERN.match(line)
            if match:
                turns.append((match.group(1).strip(), match.group(2).strip()))
            else:
                # Split long unprefixed paragraphs into sentence chunks if needed
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
                for sent in sentences:
                    turns.append(("User", sent))

        episodes: list[EpisodeDraft] = []
        for idx in range(0, len(turns), max_turns_per_episode):
            chunk = turns[idx : idx + max_turns_per_episode]
            speakers = tuple(dict.fromkeys(speaker for speaker, _ in chunk))
            # Prefer user statements as primary memory content, keeping assistant context if needed
            user_statements = [msg for spk, msg in chunk if spk.casefold() in {"user", "human", "aditya"}]
            combined = " ".join(user_statements) if user_statements else " ".join(msg for _, msg in chunk)
            combined = " ".join(combined.split())
            if not combined:
                continue

            entities = self.entity_extractor.extract(combined, scope=scope)
            temporal = self.temporal_extractor.extract(combined)
            memory_type = temporal.memory_type_hint or (
                MemoryType.EPISODIC if len(chunk) > 1 else MemoryType.SEMANTIC
            )
            title = combined[:72] + ("..." if len(combined) > 72 else "")

            episodes.append(
                EpisodeDraft(
                    episode_index=len(episodes) + 1,
                    title=title,
                    content=combined,
                    memory_type=memory_type,
                    entities=entities,
                    valid_from=temporal.valid_from,
                    valid_until=temporal.valid_until,
                    importance=0.75 if entities else 0.6,
                    confidence=0.85,
                    speakers=speakers,
                    metadata={
                        "episode_index": len(episodes) + 1,
                        "turn_count": len(chunk),
                        "speakers": list(speakers),
                        "entity_names": [e.name for e in entities],
                    },
                )
            )

        return episodes
