"""FalkorDB-backed graph index for cognitive memories."""

from __future__ import annotations

import os
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from falkordb import FalkorDB

from memory_engine.kernel.models import Entity, Memory, Relationship


class GraphIndex:
    """Store and query derived memory relationships in FalkorDB."""

    def __init__(
        self,
        graph=None,
        *,
        host: str | None = None,
        port: int | None = None,
        graph_name: str = "cognitive_memory",
    ) -> None:
        if graph is not None:
            self.graph = graph
        else:
            database = FalkorDB(
                host=host or os.getenv("FALKORDB_HOST", "127.0.0.1"),
                port=port or int(os.getenv("FALKORDB_PORT", "6380")),
                password=os.getenv("FALKORDB_PASSWORD") or None,
            )
            self.graph = database.select_graph(graph_name)

    def upsert_memory(self, memory: Memory) -> None:
        """Create or update a graph node for a canonical memory."""
        self.graph.query(
            """
            MERGE (m:Memory {memory_id: $memory_id})
            SET m.content = $content,
                m.memory_type = $memory_type,
                m.status = $status,
                m.version = $version,
                m.scope = $scope,
                m.importance = $importance,
                m.confidence = $confidence,
                m.updated_at = $updated_at
            """,
            {
                "memory_id": str(memory.memory_id),
                "content": memory.content,
                "memory_type": memory.memory_type.value,
                "status": memory.status.value,
                "version": memory.version,
                "scope": memory.scope,
                "importance": memory.importance,
                "confidence": memory.confidence,
                "updated_at": memory.updated_at.isoformat(),
            },
        )
        for entity_id in memory.entity_ids:
            self.graph.query(
                """
                MERGE (e:Entity {entity_id: $entity_id})
                WITH e
                MATCH (m:Memory {memory_id: $memory_id})
                MERGE (m)-[:MENTIONS]->(e)
                """,
                {
                    "entity_id": str(entity_id),
                    "memory_id": str(memory.memory_id),
                },
            )

    def upsert_entity(self, entity: Entity) -> None:
        """Create or update a canonical entity node."""
        self.graph.query(
            """
            MERGE (e:Entity {entity_id: $entity_id})
            SET e.name = $name,
                e.entity_type = $entity_type,
                e.scope = $scope,
                e.aliases = $aliases
            """,
            {
                "entity_id": str(entity.entity_id),
                "name": entity.name,
                "entity_type": entity.entity_type,
                "scope": entity.scope,
                "aliases": list(entity.aliases),
            },
        )

    def upsert_relationship(
        self,
        relationship: Relationship,
    ) -> None:
        """Create a typed edge between two existing entity nodes."""
        relation_type = relationship.relation_type.strip().upper()

        if not relation_type.replace("_", "").isalnum():
            raise ValueError("Invalid relationship type")

        # Relationship types are Cypher identifiers, not query parameters.
        # Validate them before interpolating into the query.
        self.graph.query(
            f"""
            MATCH (source:Entity {{entity_id: $source_id}})
            MATCH (target:Entity {{entity_id: $target_id}})
            MERGE (source)-[r:{relation_type} {{
                relationship_id: $relationship_id
            }}]->(target)
            SET r.confidence = $confidence
            """,
            {
                "source_id": str(relationship.source_entity_id),
                "target_id": str(relationship.target_entity_id),
                "relationship_id": str(relationship.relationship_id),
                "confidence": relationship.confidence,
            },
        )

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
        """Idempotently persist a Dream relationship between memories."""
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
        relationship_id = relationship_id or str(uuid5(
            NAMESPACE_URL,
            f"cognitive-memory:{endpoints[0]}:{endpoints[1]}:{relation}",
        ))
        result = self.graph.query(
            """
            MATCH (a:Memory {memory_id: $first_id})
            MATCH (b:Memory {memory_id: $second_id})
            MERGE (a)-[r:RELATED_TO {relationship_id: $relationship_id}]->(b)
            SET r.relation_type = $relation_type,
                r.confidence = $confidence,
                r.status = $status,
                r.source = 'dream_engine',
                r.reason = $reason,
                r.source_memory_ids = $source_memory_ids,
                r.evidence_ids = $evidence_ids
            RETURN r.relationship_id
            """,
            {
                "first_id": endpoints[0],
                "second_id": endpoints[1],
                "relationship_id": relationship_id,
                "relation_type": relation,
                "confidence": confidence,
                "status": status,
                "reason": reason,
                "source_memory_ids": endpoints,
                "evidence_ids": sorted(set(evidence_ids)),
            },
        )
        if not result.result_set:
            raise RuntimeError(
                "Dream relationship endpoints are missing from FalkorDB"
            )

    def search_related_memories(
        self,
        entity_id: str,
        *,
        scope: str = "user",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve active memories linked to a specified entity."""
        if limit < 1:
            raise ValueError("limit must be at least 1")

        result = self.graph.query(
            """
            MATCH (m:Memory)-[:MENTIONS]->(e:Entity {entity_id: $entity_id})
            WHERE m.scope = $scope AND m.status = 'active'
            RETURN m.memory_id AS memory_id,
                   m.content AS content,
                   m.memory_type AS memory_type,
                   m.scope AS scope,
                   m.version AS version
            LIMIT $limit
            """,
            {
                "entity_id": entity_id,
                "scope": scope,
                "limit": limit,
            },
        )
        return [
            {
                "memory_id": row[0],
                "content": row[1],
                "memory_type": row[2],
                "scope": row[3],
                "version": row[4],
            }
            for row in result.result_set
        ]

    def expand_from_memories(
        self,
        memory_ids: list[str],
        *,
        scope: str = "user",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Expand semantic seed memories through shared graph entities."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not memory_ids:
            return []

        result = self.graph.query(
            """
            MATCH (seed:Memory)-[r:RELATED_TO {status: 'active'}]-(m:Memory)
            WHERE seed.memory_id IN $memory_ids
              AND seed.scope = $scope AND seed.status = 'active'
              AND m.scope = $scope AND m.status = 'active'
              AND m.memory_id <> seed.memory_id
            RETURN DISTINCT m.memory_id AS memory_id
            LIMIT $limit
            """,
            {"memory_ids": memory_ids, "scope": scope, "limit": limit},
        )
        related_ids = {row[0] for row in result.result_set}
        remaining = max(0, limit - len(related_ids))
        if remaining:
            shared = self.graph.query(
                """
                MATCH (seed:Memory)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(m:Memory)
                WHERE seed.memory_id IN $memory_ids
                  AND seed.scope = $scope AND seed.status = 'active'
                  AND m.scope = $scope AND m.status = 'active'
                  AND m.memory_id <> seed.memory_id
                RETURN DISTINCT m.memory_id AS memory_id
                LIMIT $limit
                """,
                {"memory_ids": memory_ids, "scope": scope, "limit": remaining},
            )
            related_ids.update(row[0] for row in shared.result_set)
        return [{"memory_id": memory_id} for memory_id in sorted(related_ids)[:limit]]

    def close(self) -> None:
        """Close the underlying graph connection when supported."""
        database = getattr(self.graph, "connection", None)
        if database is not None and hasattr(database, "close"):
            database.close()
