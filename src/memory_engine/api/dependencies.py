"""Shared dependencies for the Cognitive Memory API."""

import logging
import os
from functools import lru_cache
from pathlib import Path

from memory_engine.api.chat_provider import ChatProvider, build_chat_provider
from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.decision import JEV, GeminiJEVAdapter
from memory_engine.dreaming import DreamOrchestrator, DreamQueue, DreamResultStore
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)


def _indexing_enabled() -> bool:
    """Return whether derived indexes are explicitly enabled."""
    return os.getenv("MEMORY_INDEXING_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@lru_cache(maxsize=1)
def get_memory_service() -> PersistentMemoryService:
    """Create the shared persistent memory service."""
    data_dir = Path(
        os.environ.get("MEMORY_DATA_DIR", ".memory_data")
    ).resolve()

    data_dir.mkdir(parents=True, exist_ok=True)

    repository = SQLiteMemoryRepository(
        data_dir / "memories.sqlite3"
    )

    # Keep existing tests and local development independent of Docker.
    if not _indexing_enabled():
        return PersistentMemoryService(repository)

    # Import external index adapters only when indexing is enabled.
    from memory_engine.storage.index_sync import IndexSynchronizer
    from memory_engine.storage.vector_index import VectorIndex

    backend = os.getenv("MEMORY_INDEX_BACKEND", "external").strip().lower()
    if backend == "embedded":
        from qdrant_client import QdrantClient
        from memory_engine.storage.in_memory_graph import EmbeddedGraphIndex

        qdrant_dir = data_dir / "qdrant"
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        graph_index = EmbeddedGraphIndex()
        vector_index = VectorIndex(client=QdrantClient(path=str(qdrant_dir)))
    else:
        from memory_engine.storage.graph_index import GraphIndex

        graph_index = GraphIndex()
        vector_index = VectorIndex(
            url=os.getenv(
                "QDRANT_URL",
                "http://127.0.0.1:6333",
            )
        )

    synchronizer = IndexSynchronizer(
        canonical_source=repository,
        graph_index=graph_index,
        vector_index=vector_index,
        job_repository=repository,
    )

    return PersistentMemoryService(
        repository,
        index_synchronizer=synchronizer,
    )


@lru_cache(maxsize=1)
def get_evidence_registry() -> EvidenceRegistry:
    """Create the shared evidence registry."""
    data_dir = Path(
        os.environ.get("MEMORY_DATA_DIR", ".memory_data")
    ).resolve()

    object_store = ObjectStore(data_dir / "objects")

    service = get_memory_service()
    sqlite_repo = service.repository if hasattr(service.repository, "get_evidence") else None
    return EvidenceRegistry(
        data_dir / "evidence",
        object_store,
        sqlite_repository=sqlite_repo,
    )


logger = logging.getLogger(__name__)


def get_jev_provider():
    """Select the JEV decision backend from MEMORY_JEV_PROVIDER."""
    provider = os.getenv("MEMORY_JEV_PROVIDER", "deterministic").strip().lower()
    if provider == "deterministic":
        return JEV()
    if provider == "gemini":
        if not os.getenv("GEMINI_API_KEY", "").strip():
            logger.warning(
                "MEMORY_JEV_PROVIDER=gemini selected, but GEMINI_API_KEY is missing; "
                "falling back to deterministic JEV."
            )
            return JEV()
        return GeminiJEVAdapter()
    if provider == "typesafe":
        if not os.getenv("TYPESAFE_API_KEY", "").strip():
            logger.warning(
                "MEMORY_JEV_PROVIDER=typesafe selected, but TYPESAFE_API_KEY is missing; "
                "falling back to deterministic JEV."
            )
            return JEV()
        from memory_engine.decision.typesafe_adapter import TypeSafeJEVAdapter

        return TypeSafeJEVAdapter()
    raise ValueError(
        f"Unknown MEMORY_JEV_PROVIDER={provider!r}. "
        "Expected one of: 'deterministic', 'gemini', 'typesafe'."
    )


@lru_cache(maxsize=1)
def get_memory_orchestrator() -> MemoryOrchestrator:
    """Create the shared memory orchestration service."""
    return MemoryOrchestrator(
        memory_service=get_memory_service(),
        evidence_registry=get_evidence_registry(),
        jev=get_jev_provider(),
    )
def get_index_synchronizer():
    """Return the configured index synchronizer, if indexing is enabled."""
    return get_memory_service().index_synchronizer

def get_vector_index():
    """Return the configured vector index, if indexing is enabled."""
    synchronizer = get_index_synchronizer()

    if synchronizer is None:
        return None

    return synchronizer.vector_index


@lru_cache(maxsize=1)
def get_dream_orchestrator() -> DreamOrchestrator | None:
    """Build the Dream worker when graph indexing is configured."""
    memory_service = get_memory_service()
    synchronizer = memory_service.index_synchronizer
    if synchronizer is None:
        return None

    data_dir = Path(
        os.environ.get("MEMORY_DATA_DIR", ".memory_data")
    ).resolve()
    return DreamOrchestrator(
        queue=DreamQueue(data_dir / "dream_jobs.sqlite3"),
        memory_service=memory_service,
        result_store=DreamResultStore(data_dir / "dream_results.sqlite3"),
        graph_index=synchronizer.graph_index,
    )


def get_chat_provider() -> ChatProvider:
    """Resolve the configured LLM chat provider."""
    return build_chat_provider()
