"""Request and response schemas for the versioned Memory API."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from memory_engine.kernel.models import MemoryStatus, MemoryType


class MemoryCreateRequest(BaseModel):
    """Request to create a canonical memory with supporting evidence."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=100_000)
    memory_type: MemoryType = MemoryType.SEMANTIC
    source: str = Field(min_length=1, max_length=500)
    scope: str = Field(default="user", min_length=1, max_length=200)
    entity_ids: list[str] = Field(default_factory=list, max_length=100)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryResponse(BaseModel):
    """Public representation of a canonical memory."""

    memory_id: str
    content: str
    memory_type: MemoryType
    status: MemoryStatus
    evidence_ids: list[str]
    created_at: datetime
    updated_at: datetime
    learned_at: datetime
    version: int
    importance: float
    confidence: float
    scope: str
    metadata: dict[str, Any]


class MemoryListResponse(BaseModel):
    """A collection of canonical memories."""

    items: list[MemoryResponse]
    count: int

class MemoryUpdateRequest(BaseModel):
    """Request to update an existing canonical memory."""

    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=1)
    content: str | None = Field(default=None, min_length=1, max_length=100_000)
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] | None = None

class ExperienceRequest(BaseModel):
    """Incoming experience to be evaluated for memory storage."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=100_000)
    source: str = Field(default="conversation", min_length=1, max_length=500)
    scope: str = Field(default="user", min_length=1, max_length=200)
    entity_ids: list[str] = Field(default_factory=list, max_length=100)
    memory_type: MemoryType = MemoryType.SEMANTIC
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OrchestrationResponse(BaseModel):
    """Outcome of evaluating an incoming experience."""

    event_id: str
    action: str
    reason: str
    confidence: float
    requires_review: bool
    memory: MemoryResponse | None = None
    evidence_id: str | None = None

class MemorySearchRequest(BaseModel):
    """Request for semantic memory retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=10_000)
    scope: str = Field(default="user", min_length=1, max_length=200)
    limit: int = Field(default=10, ge=1, le=100)
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    max_context_tokens: int = Field(default=3000, ge=100, le=16000)


class MemorySearchResult(BaseModel):
    """A semantically retrieved canonical memory."""

    memory: MemoryResponse
    score: float


class MemorySearchResponse(BaseModel):
    """Results returned by semantic memory search."""

    query: str
    items: list[MemorySearchResult]
    count: int


class RetrievedEvidence(BaseModel):
    evidence_id: str
    source: str
    content_hash: str
    observed_at: datetime
    source_uri: str | None = None
    source_span: str | None = None
    metadata: dict[str, Any]
    content: str


class RetrievedMemory(BaseModel):
    memory: MemoryResponse
    score: float
    relation: str
    evidence: list[RetrievedEvidence]
    evidence_complete: bool = True
    evidence_errors: list[str] = Field(default_factory=list)


class MemoryRetrieveResponse(BaseModel):
    query: str
    scope: str
    items: list[RetrievedMemory]
    count: int
    context: str
    context_truncated: bool = False
    raw_history_tokens_estimate: int = 0
    context_tokens_estimate: int = 0


class ConversationIngestRequest(BaseModel):
    """Multi-turn conversation transcript to segment into episodes & entities."""

    model_config = ConfigDict(extra="forbid")

    conversation: str = Field(min_length=1, max_length=200_000)
    scope: str = Field(default="user", min_length=1, max_length=200)
    source: str = Field(default="conversation", min_length=1, max_length=500)
    max_turns_per_episode: int = Field(default=2, ge=1, le=10)


class ConversationIngestResponse(BaseModel):
    scope: str
    episode_count: int
    memories_created: int
    entities_extracted: list[dict[str, Any]]
    episodes: list[dict[str, Any]]


class DreamTriggerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_memory_ids: list[str] = Field(default_factory=list)
    auto_consolidate: bool = True


class DreamTriggerResponse(BaseModel):
    job_id: str
    status: str
    examined_memories: int
    discovered_relationships: int
    duplicate_candidates: int
    conflict_candidates: int
    mutations_applied: int


class MemoryStatsResponse(BaseModel):
    total_memories: int
    active_memories: int
    superseded_memories: int
    archived_memories: int
    by_type: dict[str, int]
    total_entities: int
    total_relationships: int
    total_events: int
    storage_reduction_percent: float


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: str
    status: str | None = None
    memory_type: str | None = None
    scope: str | None = None
    importance: float | None = None
    content: str | None = None


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    confidence: float = 1.0


class MemoryGraphResponse(BaseModel):
    scope: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    node_count: int
    edge_count: int


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=32_000)
    scope: str = Field(default="user", min_length=1, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)
    max_context_tokens: int = Field(default=2000, ge=100, le=16000)


class ChatUsedMemory(BaseModel):
    memory_id: str
    snippet: str
    score: float
    relation: str
    evidence_ids: list[str]


class ChatResponse(BaseModel):
    answer: str
    used_memories: list[ChatUsedMemory]
    provider: str
    latency_ms: float
    ingestion_status: str = "stored"

