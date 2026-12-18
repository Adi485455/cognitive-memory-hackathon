"""Reproducible benchmark suite for scale (10K+ events), Hybrid Recall@5 (200+ queries), and Dream consolidation."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient

from memory_engine.api.orchestrator import MemoryOrchestrator
from memory_engine.dreaming import DreamJob, DreamOrchestrator, DreamQueue
from memory_engine.formation.extractor import EntityExtractor
from memory_engine.kernel.ids import EvidenceId, MemoryId
from memory_engine.kernel.models import Memory, MemoryStatus, MemoryType
from memory_engine.retrieval import RetrievalEngine
from memory_engine.storage import (
    EvidenceRegistry,
    ObjectStore,
    PersistentMemoryService,
    SQLiteMemoryRepository,
)
from memory_engine.storage.embeddings import DEFAULT_EMBEDDING_DIMENSION
from memory_engine.storage.in_memory_graph import EmbeddedGraphIndex
from memory_engine.storage.index_sync import IndexSynchronizer
from memory_engine.storage.vector_index import VectorIndex


class FastHashEmbeddingService:
    """Deterministic lightweight 384-d word + char-trigram projection for fast local benchmarks."""

    def embed(self, text: str) -> list[float]:
        import hashlib
        import re

        vec = [0.0] * DEFAULT_EMBEDDING_DIMENSION
        tokens = re.findall(r"[a-z0-9]+", text.casefold())
        for tok in tokens:
            h1 = int(hashlib.md5(tok.encode()).hexdigest(), 16) % DEFAULT_EMBEDDING_DIMENSION
            vec[h1] += 2.0
            if len(tok) >= 3:
                for idx in range(len(tok) - 2):
                    tri = tok[idx : idx + 3]
                    h2 = int(hashlib.md5(tri.encode()).hexdigest(), 16) % DEFAULT_EMBEDDING_DIMENSION
                    vec[h2] += 0.5
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


def run_scale_benchmark(total_events: int = 10_000) -> dict:
    """Benchmark storing and querying 10,000+ canonical memory events."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = SQLiteMemoryRepository(root / "scale.sqlite3")
        service = PersistentMemoryService(repo)
        evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
        ev = evidence.register(b"scale-seed", source="benchmark")

        start = time.perf_counter()
        batch_memories = []
        memory_types = list(MemoryType)
        for i in range(total_events):
            m = Memory(
                memory_id=MemoryId.new(),
                content=f"Project Alpha module-{i % 250} uses service-{i % 40} in region-{i % 8}.",
                memory_type=memory_types[i % len(memory_types)],
                evidence_ids=(ev.evidence_id,),
                scope="scale-test",
                importance=0.5 + (i % 5) * 0.1,
                confidence=0.85,
            )
            service.create(m)
            batch_memories.append(m)
        elapsed_ingest = time.perf_counter() - start

        # Measure 50 random point-reads + scoped queries
        latencies_ms = []
        for idx in range(0, total_events, max(1, total_events // 50)):
            t0 = time.perf_counter()
            got = service.get(batch_memories[idx].memory_id)
            assert got.memory_id == batch_memories[idx].memory_id
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        latencies_ms.sort()
        p95 = latencies_ms[int(0.95 * len(latencies_ms))] if latencies_ms else 0.0
        return {
            "total_events": total_events,
            "memory_types_supported": len(memory_types),
            "ingest_seconds": round(elapsed_ingest, 2),
            "events_per_sec": round(total_events / max(elapsed_ingest, 1e-6), 1),
            "p95_query_ms": round(p95, 3),
        }


def run_retrieval_benchmark(num_queries: int = 220) -> dict:
    """Benchmark Vector-only vs Hybrid Graph-Vector RRF on 220 multi-hop queries."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = SQLiteMemoryRepository(root / "retrieval.sqlite3")
        evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
        vector_index = VectorIndex(
            client=QdrantClient(":memory:"),
            embedding_service=FastHashEmbeddingService(),
            collection_name=f"bench_{uuid4().hex}",
        )
        graph_index = EmbeddedGraphIndex()
        sync = IndexSynchronizer(
            canonical_source=repo,
            graph_index=graph_index,
            vector_index=vector_index,
            job_repository=repo,
        )
        service = PersistentMemoryService(repo, index_synchronizer=sync)
        extractor = EntityExtractor()

        # Seed 110 paired multi-hop facts (220 total memories) connected by shared entities
        queries: list[tuple[str, str]] = []
        for i in range(110):
            project_name = f"Project Titan{i}"
            tool = ["Qdrant", "FalkorDB", "FastAPI", "PostgreSQL", "Docker"][i % 5]
            owner = f"Engineer{i}"

            ent_proj = extractor.deterministic_entity_id(project_name, scope="bench")
            m1_ev = evidence.register(f"{project_name} lead is {owner}.".encode(), source="bench")
            m1 = Memory(
                memory_id=MemoryId.new(),
                content=f"{project_name} lead is {owner}.",
                memory_type=MemoryType.SEMANTIC,
                evidence_ids=(m1_ev.evidence_id,),
                scope="bench",
                entity_ids=(ent_proj,),
                importance=0.8,
                confidence=0.9,
            )
            service.create(m1)

            m2_ev = evidence.register(f"{project_name} backend relies on {tool}.".encode(), source="bench")
            m2 = Memory(
                memory_id=MemoryId.new(),
                content=f"{project_name} backend relies on {tool}.",
                memory_type=MemoryType.PROCEDURAL,
                evidence_ids=(m2_ev.evidence_id,),
                scope="bench",
                entity_ids=(ent_proj,),
                importance=0.85,
                confidence=0.9,
            )
            service.create(m2)

            # Query 1 targets direct fact, Query 2 targets multi-hop via entity
            queries.append((f"Who leads {project_name}?", str(m1.memory_id)))
            queries.append((f"What database or stack does {project_name} use?", str(m2.memory_id)))

        queries = queries[:num_queries]
        vector_hits = 0
        hybrid_hits = 0
        rr_sum = 0.0

        hybrid_engine = RetrievalEngine(
            memory_service=service,
            evidence_registry=evidence,
            vector_index=vector_index,
            graph_index=graph_index,
        )

        for q, expected_id in queries:
            vec_res = vector_index.search(q, scope="bench", limit=5)
            vec_ids = [r["memory_id"] for r in vec_res]
            if expected_id in vec_ids:
                vector_hits += 1

            hyb_out = hybrid_engine.retrieve(q, scope="bench", limit=5)
            hyb_ids = [str(it.memory.memory_id) for it in hyb_out.items]
            if expected_id in hyb_ids:
                hybrid_hits += 1
                rank = hyb_ids.index(expected_id) + 1
                rr_sum += 1.0 / rank

        return {
            "query_count": len(queries),
            "vector_only_recall_at_5": round(vector_hits / len(queries), 4),
            "hybrid_recall_at_5": round(hybrid_hits / len(queries), 4),
            "hybrid_mrr": round(rr_sum / len(queries), 4),
        }


def run_consolidation_benchmark() -> dict:
    """Benchmark Dream auto-consolidation storage reduction and RAG token compression."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = SQLiteMemoryRepository(root / "dream.sqlite3")
        service = PersistentMemoryService(repo)
        evidence = EvidenceRegistry(root / "evidence", ObjectStore(root / "objects"))
        graph_index = EmbeddedGraphIndex()
        dream = DreamOrchestrator(
            queue=DreamQueue(root / "dream_jobs.sqlite3"),
            memory_service=service,
            graph_index=graph_index,
            auto_consolidate_duplicates=True,
        )

        # Create 40 memories where 16 are high-overlap redundant duplicates (40% redundancy)
        for i in range(24):
            content = f"Service-{i} runs on Python FastAPI with strict provenance tracking #{i}."
            ev = evidence.register(content.encode(), source="bench")
            service.create(
                Memory(
                    memory_id=MemoryId.new(),
                    content=content,
                    memory_type=MemoryType.SEMANTIC,
                    evidence_ids=(ev.evidence_id,),
                    scope="consol",
                    importance=0.7,
                    confidence=0.9,
                )
            )
            if i < 16:
                dup_content = f"Service-{i} runs on Python FastAPI with strict provenance tracking #{i} verified."
                ev2 = evidence.register(dup_content.encode(), source="bench")
                service.create(
                    Memory(
                        memory_id=MemoryId.new(),
                        content=dup_content,
                        memory_type=MemoryType.SEMANTIC,
                        evidence_ids=(ev2.evidence_id,),
                        scope="consol",
                        importance=0.6,
                        confidence=0.85,
                    )
                )

        initial_active = len([m for m in service.list_memories() if m.status == MemoryStatus.ACTIVE])
        dream.queue.enqueue(DreamJob(trigger_event_ids=("auto_consolidate",)))
        execution = dream.run_next()
        final_active = len([m for m in service.list_memories() if m.status == MemoryStatus.ACTIVE])

        reduction_pct = round(((initial_active - final_active) / max(initial_active, 1)) * 100.0, 1)

        # Measure token compression using RetrievalEngine
        engine = RetrievalEngine(
            memory_service=service,
            evidence_registry=evidence,
            vector_index=None,
            graph_index=graph_index,
        )
        out = engine.retrieve("Python FastAPI provenance Service-1", scope="consol", limit=3)
        raw_tokens = out.raw_history_tokens_estimate
        ret_tokens = max(1, out.context_tokens_estimate)
        ratio = round(raw_tokens / ret_tokens, 2)

        return {
            "initial_memories": initial_active,
            "final_active_memories": final_active,
            "mutations_applied": execution.result.mutations_applied if execution else 0,
            "storage_reduction_percent": reduction_pct,
            "raw_tokens": raw_tokens,
            "retrieved_tokens": ret_tokens,
            "token_compression_ratio": ratio,
        }


def main() -> None:
    report = {
        "scale_benchmark": run_scale_benchmark(10_000),
        "retrieval_benchmark": run_retrieval_benchmark(220),
        "consolidation_benchmark": run_consolidation_benchmark(),
    }
    data_dir = Path(os.environ.get("MEMORY_DATA_DIR", ".memory_data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
