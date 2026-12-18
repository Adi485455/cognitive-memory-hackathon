# Cognitive Memory Engine — Complete Technical Reference & Future Roadmap

**Repository / Workspace:** `/Users/aditya/Documents/cognitive-memory-hackathon`  
**Package:** `cognitive-memory-engine` (`v0.1.0`, Python `>=3.11`, verified on `3.14.8`)  
**API Version:** `v1.0.0` (FastAPI + Pydantic v2)  
**Verified Test Status:** **206 passed** (`0` failed, `4.49s` via `.venv/bin/python -m pytest tests/ -q`)

---

## 1. Core Philosophy & Architectural Invariants

1. **SQLite is the Single Canonical Source of Truth:** Every accepted memory, version, lifecycle status, domain event, entity, and Dream relationship lives canonically in `SQLiteMemoryRepository`.
2. **Derived Indexes Are Eventually Consistent:** Qdrant (`VectorIndex`) and FalkorDB / `EmbeddedGraphIndex` (`GraphIndex`) are derived read/traversal indexes. Writes to canonical SQLite enqueue a durable job in `index_sync_jobs`; if an index write fails, `IndexSyncWorker` retries with exponential backoff (`min(2 ** min(attempts, 8), 300)` seconds) and runs periodic full reconciliation.
3. **JEV Decides, MemoryManager Mutates:** Decision engines (`JEV`, `GeminiJEVAdapter`, `TypeSafeJEVAdapter`) only return a `JEVDecision` recommendation. They never mutate storage directly.
4. **Immutable Provenance:** Raw evidence bytes are stored once in content-addressed SHA-256 `ObjectStore` files and registered in `EvidenceRegistry` **before** any canonical memory is persisted.
5. **History Is Never Destroyed:** Memories transition `ACTIVE -> SUPERSEDED -> ARCHIVED` (or `ACTIVE -> ARCHIVED`); archived memories are terminal and immutable, preserving full auditability in `domain_events`.

---

## 2. Layer-by-Layer Module & File Reference

### 2.1 Layer 1: Canonical Kernel (`src/memory_engine/kernel/`)
| File | Key Symbols & Exact Behavior |
|---|---|
| `ids.py` | `StableId` (UUIDv4-validated frozen dataclass), `MemoryId`, `EntityId`, `RelationshipId`, `EvidenceId`, `EventId`, `DecisionId`. |
| `identity.py` | `new_id(id_type)`, `require_id_type(value, expected_type)`. |
| `models.py` | `MemoryStatus` (`active`, `superseded`, `archived`); `MemoryType` (**6 types**: `episodic`, `semantic`, `procedural`, `preference`, `temporal`, `reflective`); `Evidence` (requires non-empty `source`, `content_hash`, tz-aware `observed_at`); `Entity` (`entity_id`, `name`, `entity_type`, `scope`, `aliases`); `Relationship` (`source_entity_id`, `target_entity_id`, `relation_type`, `confidence` 0..1, `valid_from`/`valid_until`); `Memory` (frozen dataclass with `version >= 1`, `importance` 0..1, `confidence` 0..1, `evidence_ids` non-empty, `entity_ids`, `supersedes`, `valid_from`/`valid_until`, `metadata`). |
| `lifecycle.py` | `_ALLOWED_TRANSITIONS`: `ACTIVE -> {SUPERSEDED, ARCHIVED}`, `SUPERSEDED -> {ARCHIVED}`, `ARCHIVED -> {}`. `can_transition()`, `transition()`. |
| `versioning.py` | `VersionConflictError`, `validate_expected_version(current, expected)`, `next_version(current)`. |
| `events.py` | `MemoryEventType` (`memory.created`, `memory.updated`, `memory.superseded`, `memory.archived`, `memory.reinforced`, `memory.relationship_created`); `MemoryDomainEvent` (`event_id`, `event_type`, `memory_id`, `memory_version`, `occurred_at`, `operation_id`, `metadata`). |
| `manager.py` | `MemoryManager` (in-memory `RLock`-guarded mutation boundary with `create`, `get`, `list_memories`, `list_events`, `update`, `supersede`, `archive`). Raises `MemoryNotFoundError` on missing ID. |

---

### 2.2 Layer 2: Formation & Extraction (`src/memory_engine/formation/`)
| File | Key Symbols & Exact Behavior |
|---|---|
| `ingestion.py` | `MemoryEvent`, `ExperienceIngestor.ingest()` — collapses whitespace (`" ".join(content.split())`), validates non-empty string & timezone-aware `occurred_at`, generates UUIDv4 `event_id`. |
| `candidate.py` | `CandidateMemory`, `CandidateBuilder.build()` — packages normalized `MemoryEvent` with `memory_type`, `importance`, `confidence`, `entity_ids`, and `source_occurred_at` metadata. |
| `extractor.py` | **`EntityExtractor`**: generates deterministic UUIDv5 `EntityId` (`uuid5(NAMESPACE_URL, f"cognitive-entity:{scope}:{normalized}")`) so repeated entity mentions across turns/sessions always share the same `EntityId`. Extracts 24+ known tech/org keywords (`Python`, `FastAPI`, `Qdrant`, `FalkorDB`, `Docker`, etc.), multi-word capitalized phrases (`Project Orion`), and mid-sentence proper nouns.<br>**`TemporalExtractor`**: infers `valid_from` / `valid_until` (`currently`, `now`, `yesterday`, `last week`, `next week`, `tomorrow`, explicit `20xx` years) and `MemoryType` hints (`reflective`, `preference`, `procedural`, `episodic`, `temporal`).<br>**`EpisodeSegmenter`**: splits multi-turn transcripts (`User:` / `Assistant:` or sentences) into `EpisodeDraft` chunks (default `max_turns_per_episode=2`), extracting entities & temporal metadata per episode. |

---

### 2.3 Layer 3: JEV Decision Layer (`src/memory_engine/decision/`)
| File | Key Symbols & Exact Behavior |
|---|---|
| `jev.py` | `JEVAction` (12 enum members: `store`, `ignore`, `update`, `merge`, `supersede`, `reinforce`, `conflict`, `create_relation`, `uncertain`, `escalate`, `archive`, `decay`).<br>`JEVDecision` (`action`, `reason`, `matched_memory_id`, `target_memory_ids`, `confidence`, `requires_review`, `metadata`).<br>`JEV.evaluate()` deterministic rules:<br>1. `confidence < 0.3` → `UNCERTAIN` (`requires_review=True`)<br>2. Normalized case-folded exact match in same scope → `IGNORE`<br>3. Jaccard token overlap `>= 0.20` + correction markers (`actually`, `correction`, `i meant`, `to clarify`, `updated to`) → `UPDATE`<br>4. Jaccard `>= 0.20` + temporal change markers (`now`, `no longer`, `instead`, `switched to`, `replaced`, `currently`) → `SUPERSEDE`<br>5. Jaccard `>= 0.25` + contradiction markers (`not`, `don't`, `doesn't`, `never`, `no longer`) → `CONFLICT` (`requires_review=True`)<br>6. Jaccard `>= 0.70` and longer content → `MERGE`<br>7. Jaccard `>= 0.50` → `REINFORCE`<br>8. Shared `entity_ids` with active memories → `CREATE_RELATION`<br>9. Otherwise → `STORE`. |
| `gemini_adapter.py` | `GeminiJEVAdapter(model="gemini-2.5-flash")` — calls `google.genai.Client(api_key=GEMINI_API_KEY)` with up to 15 active memories in scope, parses JSON `JEVDecision`, validates `matched_memory_id` against real active IDs, and falls back to deterministic `JEV` if `GEMINI_API_KEY` is missing or an error occurs. |
| `typesafe_adapter.py` | `TypeSafeJEVAdapter(model="jev-latest")` — calls `TypeSafeClient.system_one()` with `Choice`, `Score`, and `Noul` questions; maps qualitative evidence scores (`weak=0.35`, `moderate=0.65`, `strong=0.90`). |

---

### 2.4 Layer 4: Storage & Index Synchronization (`src/memory_engine/storage/`)
| File | Key Symbols & Exact Behavior |
|---|---|
| `sqlite_memory_repository.py` | WAL-mode SQLite (`PRAGMA foreign_keys = ON`, `timeout=10.0`). **5 tables**:<br>- `memories(memory_id TEXT PRIMARY KEY, version INTEGER, record_json TEXT)`<br>- `domain_events(event_id TEXT PRIMARY KEY, memory_id, memory_version, occurred_at, record_json)` + `idx_events_memory`<br>- `dream_relationships(relationship_id TEXT PRIMARY KEY, source_memory_id, target_memory_id, relation_type, confidence, status, reason, evidence_ids_json, created_at, updated_at)`<br>- `index_sync_jobs(memory_id TEXT PRIMARY KEY, requested_version, attempts, last_error, updated_at)`<br>- `entities(entity_id TEXT PRIMARY KEY, scope, name, entity_type, record_json)` |
| `object_store.py` | `ObjectStore` — SHA-256 content-addressed file storage (`root/<hash[:2]>/<hash[2:]>`) with atomic `mkstemp` + `fsync` + `os.link`. |
| `evidence_registry.py` | `EvidenceRegistry` — atomic JSON registry (`evidence.json`) linking `EvidenceId` to `ObjectStore` SHA-256 `content_hash`. |
| `domain_event_store.py` | `DomainEventStore` — JSON file-backed event log (`domain_events.json`) used when running with non-SQLite `CanonicalMemoryRepository`. |
| `persistent_memory_service.py` | `PersistentMemoryService` — coordinates `MemoryManager` + `SQLiteMemoryRepository` + `IndexSynchronizer`. Supports `create`, `create_superseding`, `update`, `reinforce`, `supersede`, `archive`, `record_dream_relationship`, `list_events`, `list_events_for_memory`. Best-effort syncs to derived indexes after canonical commit. |
| `embeddings.py` | `EmbeddingService` — lazy-loaded `sentence-transformers/all-MiniLM-L6-v2` (`DEFAULT_EMBEDDING_DIMENSION = 384`), normalized `float32` vectors, rejects empty text or non-finite values. |
| `vector_index.py` | `VectorIndex` — Qdrant collection `cognitive_memories` (`COSINE`, size `384`, keyword payload indexes on `scope` and `status`). Point IDs via `uuid5(NAMESPACE_URL, f"cognitive-memory:{memory_id}")`. `search()` filters by `scope` and `status="active"`. |
| `graph_index.py` | `GraphIndex` — FalkorDB (`host=127.0.0.1`, `port=6380`, graph `cognitive_memory`). Writes `:Memory`, `:Entity`, `[:MENTIONS]`, `[:RELATED_TO]`, and custom entity relationships. `expand_from_memories()` traverses 1-hop `RELATED_TO` + 2-hop shared `:Entity` (`MENTIONS`) neighbors. |
| `in_memory_graph.py` | `EmbeddedGraphIndex` — thread-safe in-memory implementation of the exact `GraphIndex` contract for zero-Docker / single-container deployments. |
| `index_sync.py` | `IndexSynchronizer` — `sync_memory()`, `process_pending()` (respects retry backoff), and `reconcile()` (rebuilds derived indexes from canonical SQLite). |
| `index_sync_worker.py` | `IndexSyncWorker` — daemon thread (`poll_interval_seconds=2.0`, `reconcile_interval_seconds=60.0`). |

---

### 2.5 Layer 5: Hybrid Retrieval (`src/memory_engine/retrieval/`)
| File | Key Symbols & Exact Behavior |
|---|---|
| `engine.py` | `RetrievalEngine.retrieve()` executes 5 stages:<br>1. **Vector Seeds:** Qdrant `vector_index.search(query, scope, limit=max(limit*3, 20))`.<br>2. **Graph Expansion:** `graph_index.expand_from_memories(seed_ids)` + entity-seeded `graph_index.search_related_memories()` using `EntityExtractor.extract(query)`.<br>3. **Lexical Fallback:** If `vector_index is None`, scores active same-scope memories by token overlap.<br>4. **Canonical Verification & RRF Scoring:** Verifies `status == ACTIVE`, `scope == scope`, and `valid_until >= now` in SQLite; computes:<br>`score = (rrf_score * 30.0) + (0.45 * vector_score) + (0.10 * importance) + (0.05 * confidence)` where `rrf_score = 1/(60 + v_rank) + 0.85/(60 + g_rank)`. Attaches verified `Evidence` bytes.<br>5. **Token-Budgeted Context Assembly:** Caps context at `max_context_tokens * 4` chars and computes `raw_history_tokens_estimate` vs `context_tokens_estimate`. |

---

### 2.6 Layer 6: Dream Engine (`src/memory_engine/dreaming/`)
| File | Key Symbols & Exact Behavior |
|---|---|
| `config.py` | `DreamConfig`: `max_memories_per_job=100`, `max_relationships_per_job=50`, `max_duplicate_candidates_per_job=50`, `max_conflict_candidates_per_job=50`, `max_attempts=3`. |
| `models.py` | `DreamJobStatus` (`pending`, `running`, `completed`, `failed`), `DreamJob`, `DreamResult`. |
| `engine.py` | `DreamEngine` — `start_job()`, `complete_job()`, `fail_job()` state validation. |
| `queue.py` | `DreamQueue` — SQLite WAL-mode `dream_jobs` table (`dream_jobs.sqlite3`) with `BEGIN IMMEDIATE` atomic `claim_next()`, `enqueue()`, `save()`, `get()`, `list_jobs()`. |
| `candidate_selector.py` | `DreamCandidateSelector.select()` — filters `ACTIVE` memories, restricts to `job.target_memory_ids` if set, sorts deterministically by `(-importance, -confidence, created_at, memory_id)`. |
| `discovery.py` & `discovery_engine.py` | `MemoryDiscoveryEngine.discover()` — pairwise within same `scope`:<br>- `DuplicateCandidate`: token Jaccard similarity `>= 0.8`<br>- `RelationshipCandidate`: shared `entity_ids` (`relation_type="shares_entity"`, `confidence=0.8`)<br>- `ConflictCandidate`: identical non-negation claim tokens with differing negation presence. |
| `consolidation.py` | `ConsolidationDecisionEngine.evaluate()` — converts discovery candidates into `JEVDecision`s. Auto-persists `CREATE_RELATION` for `shares_entity` (`requires_review=False`, `auto_persistable=True`); flags `MERGE` (`>= minimum_duplicate_similarity`, default `0.95`, or `0.85` when `auto_consolidate_duplicates=True`) and `CONFLICT`. |
| `orchestrator.py` | `DreamOrchestrator` — `run_next()` claims job, runs selection → discovery → consolidation, persists safe `shares_entity` edges to SQLite + `graph_index`, and when `auto_consolidate_duplicates=True` (or `"auto_consolidate"` in `trigger_event_ids`), merges duplicate `evidence_ids` onto primary memory via `reinforce()` and archives the redundant duplicate via `archive()`. Saves report to `DreamResultStore` and requeues failures up to `max_attempts`. |
| `result_store.py` & `serialization.py` | `DreamResultStore` (`dream_results.sqlite3`) + JSON round-trip helpers `dream_execution_to_dict` / `dream_execution_from_dict`. |
| `worker.py` | `DreamWorker` — daemon thread polling every `5.0s` (configurable via `MEMORY_DREAM_POLL_SECONDS`). |

---

### 2.7 Layer 7: FastAPI REST API, Agent SDK & Studio UI (`src/memory_engine/api/`, `src/memory_engine/agent/`)

#### Complete API Endpoint Table (`src/memory_engine/api/app.py`)
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serves interactive **Cognitive Memory Studio & Graph Explorer** (`static/index.html`) |
| `GET` | `/health` | Process health check (`status: ok`, `api_version: v1`) |
| `POST` | `/v1/memories` | Register evidence + create canonical memory (`201`); queues background Dream pass if `entity_ids` present |
| `GET` | `/v1/memories` | List all canonical memories |
| `GET` | `/v1/memories/stats` | Counts by status (`active`, `superseded`, `archived`), all 6 `by_type`, entities, relationships, events, `storage_reduction_percent` |
| `GET` | `/v1/memories/graph` | Full knowledge graph (`nodes`, `edges`) for a `scope` |
| `GET` | `/v1/memories/{memory_id}` | Get one canonical memory |
| `GET` | `/v1/memories/{memory_id}/graph` | 1-hop neighborhood subgraph around a specific memory |
| `PATCH` | `/v1/memories/{memory_id}` | Update memory with optimistic concurrency (`expected_version`, `409` on conflict) |
| `GET` | `/v1/memories/{memory_id}/history` | Immutable `domain_events` audit trail for a memory |
| `POST` | `/v1/experiences` | Run `ExperienceIngestor` → `EntityExtractor`/`TemporalExtractor` → `CandidateBuilder` → `JEV` → `PersistentMemoryService` |
| `POST` | `/v1/conversations/ingest` | Segment multi-turn conversation into episodes, memories, and entities |
| `POST` | `/v1/memories/search` | Vector-only semantic search via Qdrant |
| `POST` | `/v1/memories/retrieve` | Hybrid Graph-Vector RRF retrieval + verified provenance + token-budgeted RAG context |
| `POST` | `/v1/dreams/run` | Enqueue & execute one Dream pass (requires `get_dream_orchestrator`) |
| `POST` | `/v1/dream` | Trigger Dream pass with `auto_consolidate` support (works in both external and embedded modes) |
| `GET` | `/v1/dream/{job_id}` | Inspect Dream job status and execution metrics |
| `POST` | `/v1/indexes/retry` | Manually process pending `index_sync_jobs` |
| `POST` | `/v1/indexes/reconcile` | Rebuild derived indexes from canonical SQLite |
| `GET` | `/v1/evaluation/latest` | Read `.memory_data/benchmark_results.json` |

#### Agent Tool SDK (`src/memory_engine/agent/tools.py`)
- `memory_remember()`, `memory_recall()`, `memory_ingest_conversation()`, `memory_history()`, `memory_graph()`, `memory_dream()` (HTTPX client wrappers targeting the FastAPI service).

---

## 3. Environment Variables & Deployment Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MEMORY_DATA_DIR` | `.memory_data` | Directory for `memories.sqlite3`, `dream_jobs.sqlite3`, `dream_results.sqlite3`, `evidence/`, `objects/`, `qdrant/`, `benchmark_results.json` |
| `MEMORY_INDEXING_ENABLED` | `false` | Enables Qdrant + Graph indexing + `IndexSyncWorker` + `DreamWorker` in FastAPI lifespan |
| `MEMORY_INDEX_BACKEND` | `external` | `external` (Qdrant HTTP + FalkorDB) or `embedded` (local disk Qdrant + `EmbeddedGraphIndex`) |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant server URL (`external` mode) |
| `FALKORDB_HOST` / `FALKORDB_PORT` / `FALKORDB_PASSWORD` | `127.0.0.1` / `6380` / `None` | FalkorDB connection (`external` mode) |
| `MEMORY_INDEX_SYNC_POLL_SECONDS` | `2` | `IndexSyncWorker` polling interval |
| `MEMORY_INDEX_RECONCILE_SECONDS` | `60` | Periodic full reconciliation interval |
| `MEMORY_DREAM_POLL_SECONDS` | `5` | `DreamWorker` polling interval |
| `GEMINI_API_KEY` / `TYPESAFE_API_KEY` / `GROQ_API_KEY` | `.env` | Provider API keys (`GEMINI_API_KEY` used by `GeminiJEVAdapter`; `TYPESAFE_API_KEY` by `TypeSafeJEVAdapter`; `GROQ_API_KEY` currently unused) |

### Docker & Compose
- `Dockerfile`: `python:3.12-slim`, defaults to `MEMORY_INDEXING_ENABLED=true`, `MEMORY_INDEX_BACKEND=embedded`, exposes `8000`.
- `compose.yaml`: 3 services — `falkordb` (`falkordb/falkordb:latest`, ports `6380:6379`, `3000:3000`), `qdrant` (`qdrant/qdrant:latest`, ports `6333`, `6334`), and `api` (`build: .`, port `8000`, `MEMORY_INDEX_BACKEND=external`).

---

## 4. Test Suite & Verified Benchmark Results

### Test Suite (25 Test Files, 206 Passing Tests)
- **Phase 1 (4 files):** `test_kernel.py`, `test_lifecycle.py`, `test_memory_manager.py`, `test_phase1_compatibility.py`
- **Phase 2 (4 files):** `test_candidate_formation.py`, `test_ingestion.py`, `test_jev.py`, `test_phase2_compatibility.py`
- **Phase 3 (1 file):** `test_evidence_storage.py`
- **Phase 4 (4 files):** `test_dream_config.py`, `test_dream_engine.py`, `test_dream_models.py`, `test_phase4_compatibility.py`
- **Phase 5 (4 files):** `test_api_endpoints.py`, `test_memory_lifecycle.py`, `test_orchestrator.py`, `test_phase5_compatibility.py`
- **Phase 6 (8 files):** `test_dream_api.py`, `test_dream_worker.py`, `test_embeddings.py`, `test_end_to_end_studio.py`, `test_graph_index.py`, `test_hybrid_retrieval_api.py`, `test_index_sync.py`, `test_vector_index.py`

### Latest Benchmark Output (`.memory_data/benchmark_results.json`)
- **Scale Benchmark (`10,000` events, `6` memory types):** `3.09s` total ingest (`3,232.7 events/sec`), `0.124 ms` p95 point-read latency.
- **Hybrid Retrieval Benchmark (`220` synthetic multi-hop queries):** Vector-only Recall@5 = `0.9227` (`92.27%`), Hybrid Graph-Vector (RRF) Recall@5 = `0.9909` (`99.09%`), Hybrid MRR = `0.8`.
- **Dream Consolidation Benchmark:** `40 → 31` active memories (`9` merges applied, `22.5%` storage reduction), `558 → 254` tokens (`2.2x` token compression).

---

## 5. Future Roadmap — What Still Needs to Be Achieved

### Priority 1: Live Interactive Demo & Deployment
1. **Add Live Memory-Powered LLM Chat (`POST /v1/chat` + UI Tab):** Wire `GEMINI_API_KEY` (`google-genai`) or `GROQ_API_KEY` (`groq`) into a `/v1/chat` endpoint that automatically calls `RetrievalEngine.retrieve()`, injects the provenance-verified context into the LLM prompt, returns the answer, and ingests the turn via `MemoryOrchestrator.process_conversation()`.
2. **Deploy Public Live Demo:** Deploy the `Dockerfile` to Render, Railway, or Fly.io (or Hugging Face Spaces) so recruiters can open the Studio UI directly from your resume link.
3. **Add `DELETE /v1/memories/{memory_id}` Endpoint:** Currently archiving is exposed via `PersistentMemoryService.archive()`, but there is no `DELETE` REST route in `app.py`.

### Priority 2: Deeper Intelligence & Real-World Accuracy
4. **LLM-Powered Entity & Temporal Extraction:** Upgrade `EntityExtractor` and `TemporalExtractor` with optional Gemini/Groq structured extraction (keeping the current regex/keyword extractor as fast zero-cost fallback) to handle arbitrary domain entities and relative dates (`"two Tuesdays ago"`, `"Q3 2025"`).
5. **Semantic Duplicate Detection in Dream Engine:** Upgrade `MemoryDiscoveryEngine.discover()` to check Qdrant cosine similarity alongside Jaccard token overlap so paraphrased duplicates (*"User loves Python"* vs *"User prefers Python for coding"*) are merged automatically, pushing storage reduction past `30%+`.
6. **Automatic `REFLECTIVE` Memory Synthesis & `SUPERSEDE`/`DECAY` Execution:** Have `DreamOrchestrator` synthesize higher-level `MemoryType.REFLECTIVE` insights from clustered episodic memories and apply time-based `DECAY` / `ARCHIVE` rules.
7. **External Public Benchmark (LoCoMo / LongMemEval):** Run `RetrievalEngine` with real `all-MiniLM-L6-v2` embeddings and live FalkorDB + Qdrant containers on a standard public benchmark (LoCoMo or LongMemEval) so your `Recall@5` and `MRR` claims are backed by an industry-standard dataset.

### Priority 3: Production Hardening
8. **API Authentication & Rate Limiting:** Add `X-API-Key` middleware and per-scope rate limiting before exposing the API publicly.
9. **Observability & Metrics:** Add structured JSON logging, `/metrics` (Prometheus) for request latency, queue depth, and index sync lag.
10. **True `MemoryOrchestrator` Wired with `GeminiJEVAdapter` via Env Flag:** Add `MEMORY_JEV_PROVIDER=deterministic|gemini|typesafe` in `dependencies.py` so switching JEV backends requires zero code changes.
