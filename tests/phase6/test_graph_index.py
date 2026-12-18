"""Unit tests for the FalkorDB graph index."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from memory_engine.kernel.ids import (
    EntityId,
    EvidenceId,
    MemoryId,
    RelationshipId,
)
from memory_engine.kernel.models import (
    Entity,
    Memory,
    MemoryStatus,
    MemoryType,
    Relationship,
)
from memory_engine.storage.graph_index import GraphIndex


class FakeQueryResult:
    def __init__(self, result_set=None):
        self.result_set = result_set or []


class FakeGraph:
    """Record graph queries without requiring a live FalkorDB server."""

    def __init__(self):
        self.queries = []
        self.next_result = FakeQueryResult()

    def query(self, query, params=None):
        self.queries.append((query, params or {}))
        return self.next_result


def make_memory(entity_ids=()):
    now = datetime.now(timezone.utc)

    return Memory(
        memory_id=MemoryId.new(),
        content="The user prefers Python for backend development.",
        memory_type=MemoryType.SEMANTIC,
        evidence_ids=(EvidenceId.new(),),
        created_at=now,
        updated_at=now,
        learned_at=now,
        status=MemoryStatus.ACTIVE,
        scope="user",
        entity_ids=tuple(entity_ids),
    )


def test_upsert_memory_writes_memory_node():
    graph = FakeGraph()
    index = GraphIndex(graph=graph)
    memory = make_memory()

    index.upsert_memory(memory)

    assert len(graph.queries) == 1

    query, params = graph.queries[0]

    assert "MERGE (m:Memory" in query
    assert params["memory_id"] == str(memory.memory_id)
    assert params["content"] == memory.content
    assert params["status"] == "active"


def test_upsert_memory_creates_entity_links():
    graph = FakeGraph()
    index = GraphIndex(graph=graph)

    entity_id = EntityId.new()
    memory = make_memory(entity_ids=(entity_id,))

    index.upsert_memory(memory)

    assert len(graph.queries) == 2

    query, params = graph.queries[1]

    assert "MERGE (e:Entity" in query
    assert "MERGE (m)-[:MENTIONS]->(e)" in query
    assert params["entity_id"] == str(entity_id)
    assert params["memory_id"] == str(memory.memory_id)


def test_upsert_entity_writes_entity_properties():
    graph = FakeGraph()
    index = GraphIndex(graph=graph)

    entity = Entity(
        entity_id=EntityId.new(),
        name="Python",
        entity_type="technology",
        scope="user",
        aliases=("Python language",),
    )

    index.upsert_entity(entity)

    query, params = graph.queries[0]

    assert "MERGE (e:Entity" in query
    assert params["entity_id"] == str(entity.entity_id)
    assert params["name"] == "Python"
    assert params["entity_type"] == "technology"
    assert params["aliases"] == ["Python language"]


def test_upsert_relationship_uses_validated_type():
    graph = FakeGraph()
    index = GraphIndex(graph=graph)

    relationship = Relationship(
        relationship_id=RelationshipId.new(),
        source_entity_id=EntityId.new(),
        target_entity_id=EntityId.new(),
        relation_type="prefers",
        confidence=0.9,
    )

    index.upsert_relationship(relationship)

    query, params = graph.queries[0]

    assert ":PREFERS {" in query
    assert params["relationship_id"] == str(
        relationship.relationship_id
    )
    assert params["confidence"] == 0.9


@pytest.mark.parametrize(
    "relation_type",
    [
        "prefers; MATCH (n)",
        "related-to",
        "type with spaces",
        "relation!",
    ],
)
def test_upsert_relationship_rejects_invalid_type(relation_type):
    graph = FakeGraph()
    index = GraphIndex(graph=graph)

    relationship = Relationship(
        relationship_id=RelationshipId.new(),
        source_entity_id=EntityId.new(),
        target_entity_id=EntityId.new(),
        relation_type=relation_type,
    )

    with pytest.raises(ValueError, match="Invalid relationship type"):
        index.upsert_relationship(relationship)

    assert graph.queries == []


def test_search_related_memories_returns_graph_results():
    graph = FakeGraph()
    graph.next_result = FakeQueryResult(
        [
            [
                "memory-123",
                "The user prefers Python.",
                "semantic",
                "user",
                1,
            ]
        ]
    )

    index = GraphIndex(graph=graph)

    results = index.search_related_memories(
        str(EntityId.new()),
        scope="user",
        limit=5,
    )

    assert results == [
        {
            "memory_id": "memory-123",
            "content": "The user prefers Python.",
            "memory_type": "semantic",
            "scope": "user",
            "version": 1,
        }
    ]


def test_search_related_memories_rejects_invalid_limit():
    index = GraphIndex(graph=FakeGraph())

    with pytest.raises(ValueError, match="limit"):
        index.search_related_memories(
            str(EntityId.new()),
            limit=0,
        )


def test_expand_from_memories_uses_seed_ids_and_scope_filters():
    graph = FakeGraph()
    graph.next_result = FakeQueryResult([["neighbor-id"]])
    index = GraphIndex(graph=graph)

    results = index.expand_from_memories(
        ["seed-id"], scope="project-a", limit=4,
    )

    query, params = graph.queries[0]
    assert "seed.memory_id IN $memory_ids" in query
    assert "seed.status = 'active'" in query
    assert "m.scope = $scope" in query
    assert params == {
        "memory_ids": ["seed-id"], "scope": "project-a", "limit": 4,
    }
    assert results == [{"memory_id": "neighbor-id"}]


def test_upsert_memory_relationship_is_idempotently_keyed():
    graph = FakeGraph()
    graph.next_result = FakeQueryResult([["relation-id"]])
    index = GraphIndex(graph=graph)

    index.upsert_memory_relationship(
        "memory-b", "memory-a", relation_type="shares_entity",
        confidence=0.8, reason="shared entity",
    )
    index.upsert_memory_relationship(
        "memory-a", "memory-b", relation_type="shares_entity",
        confidence=0.8, reason="shared entity",
    )

    first_query, first_params = graph.queries[0]
    second_query, second_params = graph.queries[1]
    assert "MERGE (a)-[r:RELATED_TO" in first_query
    assert first_params["relationship_id"] == second_params["relationship_id"]
    assert first_params["first_id"] == "memory-a"
    assert first_params["status"] == "active"
