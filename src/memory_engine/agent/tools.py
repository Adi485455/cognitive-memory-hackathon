"""Function-calling tool wrappers for LLM agents (OpenAI, Gemini, LangGraph)."""

from __future__ import annotations

from typing import Any

import httpx


def memory_remember(
    content: str,
    *,
    source: str = "agent",
    scope: str = "user",
    memory_type: str = "semantic",
    base_url: str = "http://127.0.0.1:8000",
) -> dict[str, Any]:
    """Store an experience through JEV decision & canonical persistence."""
    resp = httpx.post(
        f"{base_url.rstrip('/')}/v1/experiences",
        json={
            "content": content,
            "source": source,
            "scope": scope,
            "memory_type": memory_type,
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    return resp.json()


def memory_recall(
    query: str,
    *,
    scope: str = "user",
    limit: int = 5,
    max_context_tokens: int = 2000,
    base_url: str = "http://127.0.0.1:8000",
) -> dict[str, Any]:
    """Retrieve provenance-verified context using hybrid graph-vector RRF."""
    resp = httpx.post(
        f"{base_url.rstrip('/')}/v1/memories/retrieve",
        json={
            "query": query,
            "scope": scope,
            "limit": limit,
            "max_context_tokens": max_context_tokens,
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    return resp.json()


def memory_ingest_conversation(
    conversation: str,
    *,
    scope: str = "user",
    source: str = "conversation",
    base_url: str = "http://127.0.0.1:8000",
) -> dict[str, Any]:
    """Segment a multi-turn conversation into episodes, memories, and entities."""
    resp = httpx.post(
        f"{base_url.rstrip('/')}/v1/conversations/ingest",
        json={"conversation": conversation, "scope": scope, "source": source},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()


def memory_history(
    memory_id: str,
    *,
    base_url: str = "http://127.0.0.1:8000",
) -> dict[str, Any]:
    """Fetch the full domain-event audit trail for a canonical memory."""
    resp = httpx.get(
        f"{base_url.rstrip('/')}/v1/memories/{memory_id}/history",
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json()


def memory_graph(
    scope: str = "user",
    memory_id: str | None = None,
    *,
    base_url: str = "http://127.0.0.1:8000",
) -> dict[str, Any]:
    """Fetch the memory-entity knowledge graph for visualization or traversal."""
    url = (
        f"{base_url.rstrip('/')}/v1/memories/{memory_id}/graph"
        if memory_id
        else f"{base_url.rstrip('/')}/v1/memories/graph"
    )
    resp = httpx.get(url, params={"scope": scope}, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def memory_dream(
    *,
    auto_consolidate: bool = True,
    base_url: str = "http://127.0.0.1:8000",
) -> dict[str, Any]:
    """Trigger an async Dream Engine consolidation pass."""
    resp = httpx.post(
        f"{base_url.rstrip('/')}/v1/dream",
        json={"auto_consolidate": auto_consolidate},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()
