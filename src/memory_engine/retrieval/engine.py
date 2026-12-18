"""Hybrid graph-vector retrieval engine with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from memory_engine.formation.extractor import EntityExtractor
from memory_engine.kernel.ids import MemoryId
from memory_engine.kernel.models import MemoryStatus


@dataclass(frozen=True, slots=True)
class RankedMemoryResult:
    """One retrieved and ranked memory with provenance metadata."""

    memory: Any
    score: float
    relation: str
    vector_rank: int | None = None
    graph_rank: int | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
    evidence_complete: bool = True
    evidence_errors: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RetrievalOutput:
    """Complete hybrid retrieval output with token-compression telemetry."""

    items: tuple[RankedMemoryResult, ...]
    context: str
    context_truncated: bool
    raw_history_tokens_estimate: int
    context_tokens_estimate: int


class RetrievalEngine:
    """Combine Qdrant vector search, FalkorDB/embedded graph expansion, and RRF."""

    def __init__(
        self,
        *,
        memory_service: Any,
        evidence_registry: Any,
        vector_index: Any | None = None,
        graph_index: Any | None = None,
        entity_extractor: EntityExtractor | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.memory_service = memory_service
        self.evidence_registry = evidence_registry
        self.vector_index = vector_index
        self.graph_index = graph_index
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        *,
        scope: str = "user",
        limit: int = 10,
        score_threshold: float | None = None,
        max_context_tokens: int = 3000,
        at_time: datetime | None = None,
    ) -> RetrievalOutput:
        """Run hybrid vector + graph retrieval with RRF and SQLite verification."""
        now = at_time or datetime.now(timezone.utc)
        candidate_limit = max(limit * 3, 20)

        # 1. Semantic vector seeds
        vector_ranks: dict[str, int] = {}
        vector_scores: dict[str, float] = {}
        if self.vector_index is not None:
            seeds = self.vector_index.search(
                query,
                scope=scope,
                limit=candidate_limit,
                score_threshold=score_threshold,
            )
            for idx, row in enumerate(seeds, start=1):
                mid = str(row.get("memory_id") or "")
                if mid:
                    vector_ranks[mid] = idx
                    vector_scores[mid] = float(row.get("score", 0.0))

        # 2. Graph expansion from seeds + extracted query entities
        graph_ranks: dict[str, int] = {}
        if self.graph_index is not None:
            seed_ids = list(vector_ranks.keys())[:10]
            rank_counter = 1
            if seed_ids:
                for row in self.graph_index.expand_from_memories(
                    seed_ids,
                    scope=scope,
                    limit=candidate_limit,
                ):
                    mid = str(row.get("memory_id") or "")
                    if mid and mid not in graph_ranks:
                        graph_ranks[mid] = rank_counter
                        rank_counter += 1

            # Entity-seeded graph lookup
            if hasattr(self.graph_index, "search_related_memories"):
                query_entities = self.entity_extractor.extract(query, scope=scope)
                for ent in query_entities:
                    for row in self.graph_index.search_related_memories(
                        str(ent.entity_id),
                        scope=scope,
                        limit=limit,
                    ):
                        mid = str(row.get("memory_id") or "")
                        if mid and mid not in graph_ranks:
                            graph_ranks[mid] = rank_counter
                            rank_counter += 1

        # 3. Lexical fallback if indexes are empty/disabled
        all_ids = list(dict.fromkeys([*vector_ranks.keys(), *graph_ranks.keys()]))
        if not all_ids and self.vector_index is None:
            q_tokens = {w for w in query.casefold().split() if len(w) > 2}
            scored_fallback: list[tuple[float, str]] = []
            for mem in self.memory_service.list_memories():
                if mem.scope != scope or mem.status != MemoryStatus.ACTIVE:
                    continue
                m_tokens = set(mem.content.casefold().split())
                overlap = len(q_tokens & m_tokens)
                if overlap > 0:
                    scored_fallback.append((overlap / max(len(q_tokens), 1), str(mem.memory_id)))
            scored_fallback.sort(reverse=True)
            for idx, (sc, mid) in enumerate(scored_fallback[:limit], start=1):
                vector_ranks[mid] = idx
                vector_scores[mid] = sc
            all_ids = [mid for _, mid in scored_fallback[:limit]]

        # 4. Verify in canonical SQLite & compute RRF + importance/confidence score
        scored_items: list[tuple[float, RankedMemoryResult]] = []
        for mid in all_ids:
            try:
                memory = self.memory_service.get(MemoryId(value=mid))
            except (KeyError, ValueError):
                continue

            if memory.status != MemoryStatus.ACTIVE or memory.scope != scope:
                continue
            if memory.valid_until is not None and memory.valid_until < now:
                continue

            v_rank = vector_ranks.get(mid)
            g_rank = graph_ranks.get(mid)
            rrf_score = 0.0
            if v_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + v_rank)
            if g_rank is not None:
                rrf_score += 0.85 / (self.rrf_k + g_rank)
            # Blend normalized RRF with semantic score and memory salience
            raw_v = vector_scores.get(mid, 0.0)
            combined_score = round(
                (rrf_score * 30.0) + (0.45 * raw_v) + (0.10 * memory.importance) + (0.05 * memory.confidence),
                4,
            )

            evidence_items: list[dict[str, Any]] = []
            evidence_errors: list[str] = []
            for ev_id in memory.evidence_ids:
                try:
                    ev = self.evidence_registry.get(ev_id)
                    content = self.evidence_registry.get_content(ev_id).decode("utf-8")
                    evidence_items.append(
                        {
                            "evidence_id": str(ev.evidence_id),
                            "source": ev.source,
                            "content_hash": ev.content_hash,
                            "observed_at": ev.observed_at,
                            "source_uri": ev.source_uri,
                            "source_span": ev.source_span,
                            "metadata": ev.metadata,
                            "content": content,
                        }
                    )
                except (KeyError, ValueError, UnicodeDecodeError, RuntimeError) as exc:
                    evidence_errors.append(f"{ev_id}: {type(exc).__name__}")

            relation = "hybrid" if (v_rank and g_rank) else ("semantic" if v_rank else "graph")
            scored_items.append(
                (
                    combined_score,
                    RankedMemoryResult(
                        memory=memory,
                        score=combined_score,
                        relation=relation,
                        vector_rank=v_rank,
                        graph_rank=g_rank,
                        evidence=evidence_items,
                        evidence_complete=not evidence_errors,
                        evidence_errors=evidence_errors,
                    ),
                )
            )

        scored_items.sort(key=lambda pair: pair[0], reverse=True)
        top_results = tuple(item for _, item in scored_items[:limit])

        # 5. Token-budgeted context assembly
        max_chars = max_context_tokens * 4
        blocks: list[str] = []
        remaining = max_chars
        context_truncated = False
        for item in top_results:
            evidence_text = "\n".join(
                f"Evidence {ev['evidence_id']} (source={ev['source']}; "
                f"hash={ev['content_hash']}): {ev['content']}"
                for ev in item.evidence
            )
            block = f"[{item.relation}; memory={item.memory.memory_id}] {item.memory.content}"
            if evidence_text:
                block += "\n" + evidence_text
            separator = "\n\n" if blocks else ""
            available = remaining - len(separator)
            if available <= 0:
                context_truncated = True
                break
            if len(block) > available:
                blocks.append(separator + block[:available])
                context_truncated = True
                break
            blocks.append(separator + block)
            remaining -= len(separator) + len(block)

        context = "".join(blocks)
        all_scope_chars = sum(
            len(m.content)
            for m in self.memory_service.list_memories()
            if m.scope == scope and m.status == MemoryStatus.ACTIVE
        )
        raw_tokens = max(1, all_scope_chars // 4)
        ctx_tokens = max(0, len(context) // 4)

        return RetrievalOutput(
            items=top_results,
            context=context,
            context_truncated=context_truncated,
            raw_history_tokens_estimate=raw_tokens,
            context_tokens_estimate=ctx_tokens,
        )
