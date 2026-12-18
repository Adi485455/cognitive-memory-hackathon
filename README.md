# Cognitive Memory Engine for LLM Agents

A provenance-preserving, multi-layered cognitive memory system for LLM agents. It combines a canonical SQLite memory store and immutable content-addressed evidence with derived Qdrant vector and FalkorDB/embedded graph indexes, hybrid Reciprocal Rank Fusion (RRF) retrieval, asynchronous Dream consolidation, and an interactive Studio UI.

> **Test Status:** **250 passed, 2 skipped** across Phases 1–6 (`.venv/bin/python -m pytest tests/ -q`; 2 opt-in live provider tests skip unless `RUN_LIVE_TESTS=1`).

---

## Architecture

```mermaid
flowchart LR
    UI["Studio UI (/) & LLM Agents"] <--> API["FastAPI REST API (v1)"]
    API --> Auth["Auth & Rate Limit Middleware"]
    Auth --> Formation["Ingestion, Episode Segmenter, Entity & Temporal Extractors"]
    Formation --> JEV["JEV Decision Layer (Deterministic / Gemini / TypeSafe)"]
    JEV --> Orchestrator["MemoryOrchestrator"]
    Orchestrator --> Evidence["EvidenceRegistry + SHA-256 ObjectStore"]
    Orchestrator --> Service["PersistentMemoryService + MemoryManager"]
    Service --> SQLite[("SQLite (Canonical Source of Truth)")]
    SQLite -. "index_sync_jobs outbox" .-> Sync["IndexSynchronizer + IndexSyncWorker"]
    Sync --> Qdrant[("Qdrant Vector Index")]
    Sync --> Graph[("FalkorDB / EmbeddedGraphIndex")]
    API --> Retrieval["RetrievalEngine (Vector + Graph + RRF)"]
    Retrieval --> SQLite
    Retrieval --> Qdrant
    Retrieval --> Graph
    SQLite -. "DreamQueue" .-> Dream["DreamOrchestrator + DreamWorker"]
```

### Core Invariants
1. **SQLite is the single canonical source of truth.** Vector (Qdrant) and Graph (FalkorDB / `EmbeddedGraphIndex`) are derived, eventually-consistent indexes backed by a durable `index_sync_jobs` outbox with dead-lettering (`MEMORY_INDEX_SYNC_MAX_ATTEMPTS`) and drift-repairing `reconcile()`.
2. **JEV decides; `MemoryManager` mutates.** Decision adapters (`JEV`, `GeminiJEVAdapter`, `TypeSafeJEVAdapter`) only return `JEVDecision` recommendations and never mutate canonical state directly.
3. **History is never destroyed.** Canonical lifecycle transitions are `ACTIVE -> SUPERSEDED -> ARCHIVED` (or `ACTIVE -> ARCHIVED`). `ARCHIVED` is terminal, and every mutation appends an immutable `MemoryDomainEvent` to `domain_events`.
4. **Evidence is atomic with memory writes.** Raw bytes are written to content-addressed SHA-256 `ObjectStore` first (with 1h-aged orphan GC via `sweep_orphans()`), and evidence metadata (`evidence_records`) commits in the same SQLite transaction as `memories` and `domain_events`.
5. **Concurrency & idempotency safety.** Active duplicates are prevented at the DB layer via a partial `UNIQUE` index (`scope, normalized_hash`), `Idempotency-Key` writes are principal-scoped with `in_progress` locking (`409` on concurrent replay, `422` on payload mismatch), and `DreamQueue` + `DreamResultStore` share `dream.sqlite3` with lease reaping and stale-attempt rejection.

---

## Key Features

- **6 Memory Types (`MemoryType`):** `episodic`, `semantic`, `procedural`, `preference`, `temporal`, `reflective`.
- **Conversation Segmentation & Extraction:** `EpisodeSegmenter`, `EntityExtractor` (deterministic UUIDv5 `EntityId`s), and `TemporalExtractor` (`valid_from` / `valid_until` and type hints).
- **9-Rule Deterministic JEV (`src/memory_engine/decision/jev.py`):**
  1. `confidence < 0.3` → `UNCERTAIN` (`requires_review=True`)
  2. Normalized case-folded exact match in same scope → `IGNORE`
  3. Jaccard overlap `>= 0.20` + correction markers (`actually`, `correction`, `i meant`, `to clarify`, `updated to`) → `UPDATE`
  4. Jaccard overlap `>= 0.20` + temporal markers (`now`, `no longer`, `instead`, `switched to`, `replaced`, `currently`) → `SUPERSEDE`
  5. Jaccard overlap `>= 0.25` + contradiction markers (`not`, `don't`, `doesn't`, `never`, `no longer`) → `CONFLICT` (`requires_review=True`)
  6. Jaccard overlap `>= 0.70` with longer content → `MERGE`
  7. Jaccard overlap `>= 0.50` → `REINFORCE`
  8. Shared `entity_ids` with active memories → `CREATE_RELATION`
  9. Default fallback → `STORE`
- **Pluggable JEV Providers (`MEMORY_JEV_PROVIDER`):** `deterministic` (default), `gemini` (`GeminiJEVAdapter` via `google-genai`), or `typesafe` (`TypeSafeJEVAdapter`). Missing API keys log a warning and fall back to `deterministic`; unknown provider names fail fast at startup.
- **Hybrid Graph-Vector Retrieval (`RetrievalEngine`):** Combines Qdrant semantic seeds (`all-MiniLM-L6-v2`, 384-dim), 1-hop `RELATED_TO` + 2-hop shared-entity graph expansion, Reciprocal Rank Fusion (`k=60`) blended with vector score, importance, and confidence, SQLite status/scope/temporal filtering, and token-budgeted RAG context assembly.
- **Dream Engine (`src/memory_engine/dreaming/`):** Persistent SQLite `DreamQueue` + `DreamWorker` polling thread that selects active memories, discovers duplicates/shared-entity relationships/conflicts, persists safe `shares_entity` graph edges, and (when `auto_consolidate=True`) merges duplicate evidence IDs and archives redundant memories.
- **Cognitive Memory Studio UI (`/`):** Built-in 5-tab web dashboard for conversation ingestion, interactive `vis-network` knowledge graph inspection, hybrid retrieval testing, Dream/evaluation metrics, and Live Agent Chat (with `X-API-Key` support).
- **Agent Tool SDK (`src/memory_engine/agent/tools.py`):** Python wrappers `memory_remember`, `memory_recall`, `memory_ingest_conversation`, `memory_history`, `memory_graph`, `memory_dream`.

---

## Quick Start

### 1. Local Setup
```bash
git clone https://github.com/Adi485455/Cognitive-Memory-for-LLM-Agents.git
cd Cognitive-Memory-for-LLM-Agents
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest httpx
# Optional TypeSafe JEV SDK support:
# pip install -e ".[typesafe]"
cp .env.example .env
```

### 2. Run the API + Studio UI (Embedded Qdrant & Graph — No Docker Required)
```bash
MEMORY_INDEXING_ENABLED=true MEMORY_INDEX_BACKEND=embedded \
  .venv/bin/uvicorn memory_engine.api.app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000/** for the Studio UI or **http://127.0.0.1:8000/docs** for OpenAPI docs.

### 3. Run Full Stack with Docker Compose (API + Qdrant + FalkorDB)
```bash
docker compose up --build
```

### 4. Run Tests
```bash
.venv/bin/python -m pytest tests/ -q
```

---

## REST API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Interactive Cognitive Memory Studio UI (public) |
| `GET` | `/health` | Health check (public) |
| `POST` | `/v1/memories` | Register evidence and create a canonical memory |
| `GET` | `/v1/memories` | List all canonical memories |
| `GET` | `/v1/memories/stats` | Counts by status, all 6 memory types, entities, events, storage reduction % |
| `GET` | `/v1/memories/graph` | Full memory-entity knowledge graph (`nodes`, `edges`) for a scope |
| `GET` | `/v1/memories/{memory_id}` | Fetch one canonical memory |
| `GET` | `/v1/memories/{memory_id}/graph` | 1-hop neighborhood subgraph around a memory |
| `PATCH` | `/v1/memories/{memory_id}` | Update memory with optimistic concurrency (`expected_version`) |
| `DELETE` | `/v1/memories/{memory_id}` | Soft-delete (archive) memory, preserving history and removing from active retrieval/indexes (`409` if already archived or version conflict) |
| `GET` | `/v1/memories/{memory_id}/history` | Immutable `domain_events` history for a memory |
| `POST` | `/v1/experiences` | Process an experience through extraction + JEV + canonical persistence |
| `POST` | `/v1/conversations/ingest` | Segment a multi-turn conversation into episodes, memories, and entities |
| `POST` | `/v1/chat` | Retrieve memories first, generate LLM answer (Gemini/Groq), then ingest user turn |
| `POST` | `/v1/memories/search` | Vector-only semantic search via Qdrant |
| `POST` | `/v1/memories/retrieve` | Hybrid Graph-Vector RRF retrieval + verified evidence + RAG context |
| `POST` | `/v1/dreams/run` | Enqueue and run one Dream pass (requires `get_dream_orchestrator`) |
| `POST` | `/v1/dream` | Trigger a Dream pass with `auto_consolidate` support |
| `GET` | `/v1/dream/{job_id}` | Fetch Dream job status and execution report |
| `POST` | `/v1/indexes/retry` | Retry pending `index_sync_jobs` from the SQLite outbox |
| `POST` | `/v1/indexes/reconcile` | Rebuild derived indexes from canonical SQLite |
| `GET` | `/v1/evaluation/latest` | Read `.memory_data/benchmark_results.json` |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MEMORY_DATA_DIR` | `.memory_data` | Base directory for SQLite DBs, evidence registry, object store, and embedded Qdrant |
| `MEMORY_SQLITE_SYNCHRONOUS` | `FULL` | SQLite WAL durability mode (`FULL` default; `NORMAL` opt-in) |
| `MEMORY_SQLITE_BUSY_TIMEOUT_MS` | `5000` | SQLite lock wait timeout in milliseconds |
| `MEMORY_SQLITE_INTEGRITY_CHECK` | `true` | Run `PRAGMA integrity_check` on file-backed SQLite startup |
| `MEMORY_IDEMPOTENCY_TTL_SECONDS` | `86400` | TTL for `Idempotency-Key` response replay on `POST`/`PATCH`/`DELETE` |
| `MEMORY_IDEMPOTENCY_MAX_RESPONSE_BYTES` | `1048576` | Max cached response body size in bytes for idempotency replay |
| `MEMORY_OBJECT_GC_MIN_AGE_SECONDS` | `3600` | Minimum blob age in seconds before `ObjectStore.sweep_orphans()` deletes unreferenced objects |
| `MEMORY_INDEX_SYNC_MAX_ATTEMPTS` | `10` | Max outbox retry attempts before moving job to `dead_letter` |
| `MEMORY_DREAM_LEASE_SECONDS` | `300` | Lease timeout before stuck `RUNNING` Dream jobs are reaped |
| `MEMORY_INDEXING_ENABLED` | `false` | Enable Qdrant + Graph indexing and background `IndexSyncWorker` / `DreamWorker` |
| `MEMORY_INDEX_BACKEND` | `external` | `external` (Qdrant + FalkorDB) or `embedded` (local Qdrant + `EmbeddedGraphIndex`) |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant server URL in `external` mode |
| `FALKORDB_HOST` / `FALKORDB_PORT` / `FALKORDB_PASSWORD` | `127.0.0.1` / `6380` / empty | FalkorDB connection settings in `external` mode |
| `MEMORY_INDEX_SYNC_POLL_SECONDS` | `2` | `IndexSyncWorker` outbox poll interval |
| `MEMORY_INDEX_RECONCILE_SECONDS` | `60` | Full reconciliation interval |
| `MEMORY_DREAM_POLL_SECONDS` | `5` | `DreamWorker` queue poll interval |
| `MEMORY_JEV_PROVIDER` | `deterministic` | `deterministic`, `gemini`, or `typesafe` |
| `MEMORY_CHAT_PROVIDER` | `gemini` | `gemini` or `groq` for `POST /v1/chat` |
| `MEMORY_CHAT_TIMEOUT_SECONDS` | `20` | Upstream LLM request timeout in seconds |
| `MEMORY_CHAT_INGEST_ASSISTANT` | `false` | If `true`, also stores assistant replies with `source="assistant"` and `confidence=0.45` |
| `GEMINI_API_KEY` | empty | API key for `GeminiJEVAdapter` and `GeminiChatProvider` |
| `GROQ_API_KEY` | empty | API key for `GroqChatProvider` |
| `TYPESAFE_API_KEY` | empty | API key for `TypeSafeJEVAdapter` |
| `MEMORY_API_KEYS` | empty | Comma-separated `X-API-Key` values; when set, non-public routes require a valid key (`401` otherwise) |
| `MEMORY_RATE_LIMIT_REQUESTS` | `120` | Max requests per window per API key (or per IP when auth is off); `0` disables |
| `MEMORY_RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding window duration in seconds (`429` + `Retry-After` when exceeded) |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |

---

## Synthetic Benchmark Results

> **Note:** The metrics below come from `scripts/benchmark.py` using **synthetic data** (`220` self-generated multi-hop queries, `QdrantClient(":memory:")`, `EmbeddedGraphIndex`, and deterministic hash/trigram projection). **No public-benchmark results (e.g., LoCoMo or LongMemEval) exist yet.**

```bash
.venv/bin/python scripts/benchmark.py
```

- **Scale (`10,000` synthetic events across 6 memory types):** `3.09s` ingest (`3,232.7 events/sec`), `0.124 ms` p95 point-read latency.
- **Hybrid Retrieval (`220` self-generated queries):** Vector-only Recall@5 = `92.27%` → Hybrid Graph-Vector (RRF) Recall@5 = `99.09%` (`0.80` MRR).
- **Dream Consolidation (synthetic duplicates):** `40 -> 31` active memories (`9` merges applied, `22.5%` reduction), `558 -> 254` tokens (`2.2x` token compression).

---

## Known Limitations

1. **Evidence registration and memory writes are not atomic:** `EvidenceRegistry` writes JSON + `ObjectStore` blobs before `PersistentMemoryService` commits to SQLite. If the SQLite write fails, an unreferenced evidence record remains.
2. **Duplicate check is not concurrency-safe:** `MemoryOrchestrator.process()` evaluates `JEV` against a snapshot before writing; concurrent identical requests can both pass JEV before either commits.
3. **Evidence registry deduplicates blobs by SHA-256 content hash:** Identical content bytes share one underlying `ObjectStore` object.
4. **JEV is heuristic by default:** The built-in `JEV` uses normalized text, token Jaccard similarity, and keyword markers. `GeminiJEVAdapter` and `TypeSafeJEVAdapter` are optional and fall back to deterministic rules if keys are absent.
5. **Benchmarks are synthetic:** Current retrieval, scale, and consolidation numbers are from `scripts/benchmark.py` on self-generated data; no external public benchmark (LoCoMo / LongMemEval) has been run yet.
6. **In-memory rate limiter is per-process:** `InMemoryRateLimiter` tracks sliding windows per worker process (so effective limits multiply across multiple Uvicorn/Gunicorn workers) and uses `X-Forwarded-For` when deployed behind a reverse proxy. `/docs` and `/openapi.json` are protected by `X-API-Key` when `MEMORY_API_KEYS` is enabled.
