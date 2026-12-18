"""Embedded in-memory graph index implementing the same interface as GraphIndex."""

from __future__ import annotations

from threading import RLock
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from memory_engine.kernel.models import Entity, Memory, Relationship


class EmbeddedGraphIndex:
    """Thread-safe in-memory graph index for standalone/single-container deployments."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._memories: dict[str, dict[str, Any]] = {}
        self._entities: dict[str, dict[str, Any]] = {}
        self._mentions: set[tuple[str, str]] = set()
        self._memory_relations: dict[str, dict[str, Any]] = {}
        self._entity_relations: dict[str, dict[str, Any]] = {}

    def upsert_memory(self, memory: Memory) -> None:
        with self._lock:
            mid = str(memory.memory_id)
            self._memories[mid] = {
                "memory_id": mid,
                "content": memory.content,
                "memory_type": memory.memory_type.value,
                "status": memory.status.value,
                "version": memory.version,
                "scope": memory.scope,
                "importance": memory.importance,
                "confidence": memory.confidence,
                "updated_at": memory.updated_at.isoformat(),
            }
            for eid in memory.entity_ids:
                eid_str = str(eid)
                self._entities.setdefault(
                    eid_str,
                    {
                        "entity_id": eid_str,
                        "name": eid_str[:8],
                        "entity_type": "entity",
                        "scope": memory.scope,
                        "aliases": [],
                    },
                )
                self._mentions.add((mid, eid_str))

    def upsert_entity(self, entity: Entity) -> None:
        with self._lock:
            eid = str(entity.entity_id)
            self._entities[eid] = {
                "entity_id": eid,
                "name": entity.name,
                "entity_type": entity.entity_type,
                "scope": entity.scope,
                "aliases": list(entity.aliases),
            }

    def upsert_relationship(self, relationship: Relationship) -> None:
        with self._lock:
            rid = str(relationship.relationship_id)
            self._entity_relations[rid] = {
                "relationship_id": rid,
                "source_entity_id": str(relationship.source_entity_id),
                "target_entity_id": str(relationship.target_entity_id),
                "relation_type": relationship.relation_type.strip().upper(),
                "confidence": relationship.confidence,
            }

    def upsert_memory_relationship(
        self,
        first_memory_id: str,
        second_memory_id: str,
        *,
        relation_type: str,
        confidence: float,
        status: str = "active",
        reason: str = "",
        evidence_ids: list[str] | tuple[str, ...] = (),
        relationship_id: str | None = None,
    ) -> None:
        relation = relation_type.strip().lower()
        if not relation.replace("_", "").isalnum():
            raise ValueError("Invalid relationship type")
        if first_memory_id == second_memory_id:
            raise ValueError("A memory cannot relate to itself")
        if status not in {"active", "proposed"}:
            raise ValueError("Invalid relationship status")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        endpoints = sorted((first_memory_id, second_memory_id))
        rid = relationship_id or str(
            uuid5(
                NAMESPACE_URL,
                f"cognitive-memory:{endpoints[0]}:{endpoints[1]}:{relation}",
            )
        )
        with self._lock:
            self._memory_relations[rid] = {
                "relationship_id": rid,
                "first_id": endpoints[0],
                "second_id": endpoints[1],
                "relation_type": relation,
                "confidence": confidence,
                "status": status,
                "reason": reason,
                "evidence_ids": sorted(set(evidence_ids)),
            }

    def search_related_memories(
        self,
        entity_id: str,
        *,
        scope: str = "user",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        with self._lock:
            results = []
            for mid, eid in self._mentions:
                if eid != entity_id:
                    continue
                mem = self._memories.get(mid)
                if mem and mem["scope"] == scope and mem["status"] == "active":
                    results.append(mem)
                    if len(results) >= limit:
                        break
            return results

    def expand_from_memories(
        self,
        memory_ids: list[str],
        *,
        scope: str = "user",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not memory_ids:
            return []

        seed_set = set(memory_ids)
        related: list[str] = []
        seen: set[str] = set()

        with self._lock:
            # 1. Direct memory-to-memory relationships (Dream / JEV)
            for rel in self._memory_relations.values():
                if rel["status"] != "active":
                    continue
                a, b = rel["first_id"], rel["second_id"]
                candidate = b if a in seed_set else (a if b in seed_set else None)
                if candidate and candidate not in seed_set and candidate not in seen:
                    mem = self._memories.get(candidate)
                    if mem and mem["scope"] == scope and mem["status"] == "active":
                        seen.add(candidate)
                        related.append(candidate)
                        if len(related) >= limit:
                            return [{"memory_id": mid} for mid in related]

            # 2. Shared entity 2-hop expansion
            seed_entities = {eid for mid, eid in self._mentions if mid in seed_set}
            for mid, eid in self._mentions:
                if eid in seed_entities and mid not in seed_set and mid not in seen:
                    mem = self._memories.get(mid)
                    if mem and mem["scope"] == scope and mem["status"] == "active":
                        seen.add(mid)
                        related.append(mid)
                        if len(related) >= limit:
                            break

        return [{"memory_id": mid} for mid in related]
