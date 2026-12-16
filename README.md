# Memora — Multi-User RAG "Second Brain"

Memora is a multi-tenant personal knowledge platform. Users upload documents; the backend extracts, cleans, chunks, and indexes them for **hybrid (dense + BM25) retrieval**; a chat interface answers questions **grounded only in that user's documents**, with numbered inline citations, streamed token-by-token.

- **Backend** (`src/`, codename *Second Brain*): FastAPI · PostgreSQL · Qdrant · sentence-transformers · Groq LLM · Redis / RQ · Prometheus
- **Frontend** (`frontend/`): Next.js 16 (App Router) · React 19 · Zustand · Tailwind 4
- **Infra** (`docker/`): 6-service Docker Compose stack · GitHub Actions CI (`.github/workflows/ci.yml`)
- **Evals** (`evals/`): retrieval-quality harness with a synthetic corpus and CI-gateable metrics

---

## Table of Contents

1. [Features](#features)
2. [Tech Stack](#tech-stack)
3. [Quick Start](#quick-start)
4. [System Design](#system-design)
   - [4.1 Architecture Overview](#41-architecture-overview)
   - [4.2 Backend Layering](#42-backend-layering)
   - [4.3 Request Lifecycle & Rate Limiting](#43-request-lifecycle--rate-limiting)
   - [4.4 Document Ingestion Pipeline](#44-document-ingestion-pipeline)
   - [4.5 Chat / RAG Pipeline](#45-chat--rag-pipeline)
   - [4.6 Query Routing](#46-query-routing)
   - [4.7 Hybrid Retrieval](#47-hybrid-retrieval)
   - [4.8 Data Model](#48-data-model)
   - [4.9 Multi-Tenant Isolation](#49-multi-tenant-isolation)
   - [4.10 Security Model](#410-security-model)
   - [4.11 Caching & Resilience](#411-caching--resilience)
   - [4.12 Background Processing](#412-background-processing)
   - [4.13 Observability](#413-observability)
   - [4.14 Deployment Topology](#414-deployment-topology)
   - [4.15 Scaling & Bottlenecks](#415-scaling--bottlenecks)
   - [4.16 Failure Modes](#416-failure-modes)
5. [Frontend](#frontend)
6. [API Reference](#api-reference)
7. [Configuration](#configuration)
8. [Testing, Evals & CI](#testing-evals--ci)
9. [Operations Runbook](#operations-runbook)
10. [Project Structure](#project-structure)
11. [Migration History](#migration-history)
12. [Architecture Review & Improvement Roadmap](#architecture-review--improvement-roadmap)

---

## Features

- **Private knowledge base per user**: PDF, DOCX, TXT, Markdown, HTML, CSV (≤ 25 MB); duplicate uploads detected per user (SHA-256).
- **Idempotent async ingestion**: extract → clean → chunk → embed (dense + sparse) → index with deterministic point IDs; status polling (`pending → processing → completed | failed`); two-phase deletes that in-flight ingestion can't undo.
- **Grounded chat**: every non-small-talk message is searched; answers are grounded only when relevant chunks exist, cite sources inline as `[n]`, and return only the sources actually cited. Explicit document questions with no relevant context get a deterministic refusal — the LLM is never called with empty context for them.
- **Hybrid retrieval**: BGE dense vectors + dependency-free BM25 sparse vectors fused with Reciprocal Rank Fusion in Qdrant; optional cross-encoder reranking; history-aware query rewriting for follow-ups.
- **Streaming answers** over Server-Sent Events, persistent multi-turn conversations.
- **Hardened auth**: bcrypt, 15-min JWT access tokens held in memory, rotating refresh tokens in an `HttpOnly; SameSite=Strict` cookie, token families with reuse detection, account lockout, user-enumeration protection, CSP.
- **Defense in depth**: tenant isolation at every layer (incl. tenant-indexed Qdrant), strict upload sniffing, prompt-injection guard + delimiter neutralization, per-user cost-aware rate limits, authenticated Redis/Qdrant.
- **Production plumbing**: Prometheus metrics, JSON logs with request IDs, readiness with dimension checks, retries with jittered backoff, Redis circuit breaker, durable RQ workers, zero-downtime reindex via collection aliases, CI with Postgres + migration round-trips, retrieval evals.

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic v2 / pydantic-settings, Uvicorn |
| Relational DB | PostgreSQL 15, SQLAlchemy 2.0 (sync, psycopg2), Alembic |
| Vector store | Qdrant 1.11 — named vectors `dense` (768-d cosine, int8 quantized) + `sparse` (BM25, IDF modifier); tenant-indexed `user_id` |
| Embeddings | sentence-transformers · `BAAI/bge-base-en-v1.5` (CPU torch in Docker) |
| Sparse encoder | In-house BM25 encoder (`src/rag/sparse`) — identifier-aware tokenizer, blake2b hashing, no extra deps |
| Reranking (optional) | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Groq API — answers `openai/gpt-oss-120b`, query rewriting `llama-3.1-8b-instant` |
| Auth | bcrypt, PyJWT (HS256) |
| Cache / rate limit / queue | Redis 7 (password-protected), `redis.asyncio`, RQ |
| Document parsing | pypdf, python-docx, stdlib HTML/CSV parsers |
| Observability | prometheus-client, JSON logging, request-ID context vars |
| Frontend | Next.js 16, React 19, Zustand 5, axios, react-hook-form + zod, react-markdown + remark-gfm + rehype-sanitize, Tailwind 4, shadcn / base-ui |
| CI | GitHub Actions (ruff, pyright, pytest on SQLite + Postgres, alembic round-trip, frontend lint/tsc/build, pip-audit, npm audit, Trivy, Docker builds), Dependabot |

---

## Quick Start

### Option A — Full stack in Docker

```bash
cp .env.example .env
# Required: GROQ_API_KEY, JWT_SECRET_KEY (≥ 32 chars), POSTGRES_PASSWORD,
#           REDIS_PASSWORD (hex: openssl rand -hex 32), QDRANT_API_KEY
cd docker
docker compose --env-file ../.env up --build -d     # --env-file is required (credentials are interpolated)
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| API + Swagger | http://localhost:8000/docs |
| Metrics | http://localhost:8000/metrics |
| Qdrant dashboard | http://127.0.0.1:6333/dashboard (API key required) |

Migrations run on `app` startup (`docker/entrypoint.sh`). The first upload/chat downloads embedding weights (~440 MB) unless `STARTUP_WARMUP=true`. Postgres/Redis/Qdrant ports are bound to `127.0.0.1` only.

### Option B — Local development

```bash
cp .env.example .env                    # also set AUTH_COOKIE_SECURE=false for http://localhost
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant redis
# The app runs on the host, so point it at the published ports with credentials:
#   REDIS_URL=redis://:<REDIS_PASSWORD>@localhost:6379/0   QDRANT_API_KEY=<same as compose>

uv sync                                 # on Linux, install CPU torch first to avoid CUDA wheels
alembic upgrade head
uvicorn src.main:app --reload           # http://localhost:8000

cd frontend && npm ci
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1 npm run dev   # http://localhost:3000
```

The browser app and API must be **same-site** (e.g. both on `localhost`) for the `SameSite=Strict` refresh cookie.

---

## System Design

### 4.1 Architecture Overview

```mermaid
flowchart LR
    subgraph Client
        B["Browser — Next.js SPA<br/>access token in memory<br/>refresh token = HttpOnly cookie"]
    end

    subgraph API["FastAPI app (uvicorn ×2)"]
        MW["Middleware<br/>CORS · security headers · request-ID<br/>metrics · async rate limiter (per-user buckets)"]
        R["v1 routers<br/>auth · users · documents · chat · config"]
        S["Services<br/>Auth · Document · RAG · Conversation<br/>Embedding · LLM"]
        RAGC["RAG chain<br/>guard · router · rewriter · prompt · citations"]
        REPO["Repositories (user-scoped)<br/>SQL + VectorRepository (hybrid)"]
    end

    RQW["rq-worker ×N<br/>ingestion jobs (idempotent)"]
    PG[("PostgreSQL<br/>users · documents · conversations<br/>messages · refresh_tokens (families)")]
    QD[("Qdrant (API key)<br/>dense + sparse named vectors<br/>tenant index on user_id")]
    RD[("Redis (password)<br/>rate limits · caches · RQ")]
    FS[("upload_data volume<br/>uploads/{user}/{doc}/")]
    GQ["Groq<br/>answer model · rewrite model"]
    HF["HF weights<br/>BGE · cross-encoder"]

    B -- "REST + SSE" --> MW --> R --> S
    S --> RAGC
    S --> REPO --> PG & QD
    S --> GQ
    S --> FS
    S -. lazy load once/process .-> HF
    S -- "enqueue ingest-{doc_id}" --> RD --> RQW
    RQW --> PG & QD & FS
    MW --> RD
```

**Key design choices**

| Decision | Rationale |
|---|---|
| One Qdrant collection, `user_id` payload filter + tenant index | Scales to many tenants without per-collection overhead; isolation enforced in one module (`VectorRepository`) and accelerated by `is_tenant` indexing with payload-partitioned HNSW. |
| Hybrid dense + BM25 with RRF, scored by dense cosine | Exact identifiers (error codes, ticket IDs, names) that dense embeddings miss are recovered by the sparse leg; grounding decisions still use calibrated cosine scores. |
| Retrieve-always routing gated by relevance | "Second brain" questions rarely say "my notes"; searching every real question (~20–50 ms) and grounding only on relevant hits beats regex intent detection. |
| Sync SQLAlchemy + sync endpoints; streaming pipeline driven in a worker thread | Embedding, parsing, Groq SDK are blocking; `anyio.to_thread` keeps SSE off the event loop without an async rewrite. |
| In-process embeddings, external LLM | No per-token embedding cost and no document egress for indexing; only question, retrieved chunks, and recent history reach Groq. |
| Domain exceptions → central HTTP mapping | Services/repos are HTTP-agnostic and reusable from workers and CLIs. |
| Deterministic point IDs + delete-before-upsert + conditional status writes | Ingestion is idempotent under RQ retries and can't resurrect deleted documents. |
| Heavy models are process singletons | BGE (+ shared L1 cache, encode lock) and the cross-encoder load once per process. |

### 4.2 Backend Layering

```mermaid
flowchart TB
    E["api/v1/endpoints — thin controllers, Pydantic schemas"] --> D["api/deps.py — DI, get_current_user (sole identity source)"]
    D --> SV["services/ — business logic, raises domain exceptions"]
    SV --> RAG["rag/ — loaders · cleaners · splitters · sparse · chains (guard, router, rewriter, prompt, citations) · compressor · rerankers"]
    SV --> RP["repositories/ — SQLAlchemy (ownership-scoped) + VectorRepository (Qdrant, hybrid)"]
    RP --> M["models/ (ORM)"]
    RP --> VS["vectorstore/ — client singleton, collection/alias management, reindex CLI"]
    SV --> CORE["core/ — config · security · redis · rate limiter · metrics · logging · health"]
    MAIN["main.py — exception → HTTP mapping, middleware, lifespan"] --> E
```

Rules (also `PROJECT_RULES.md`, `CLAUDE.md`): routes never touch the DB; services never raise `HTTPException`; configuration only via `core/config.py::settings`.

### 4.3 Request Lifecycle & Rate Limiting

```
CORS → security headers → request-ID + access log → Prometheus metrics → async rate limiter → router → dependencies → handler
```

1. **Request ID** — honors `X-Request-ID` (≤ 128 chars) when `PROPAGATE_REQUEST_ID`, else a UUID; carried in a `ContextVar` on every log line and echoed back.
2. **Metrics** — path-normalized (UUIDs collapsed) counters, latency histograms, in-flight gauge.
3. **Rate limiting** — fixed window, one atomic Redis round trip (`INCR` + `EXPIRE … NX` in `MULTI/EXEC`) on `redis.asyncio`, in-memory fallback if Redis is down. Identity = user ID from a valid bearer token (decoded without DB access), else client IP (`RATE_LIMIT_TRUSTED_PROXY_COUNT` picks the Nth-from-right `X-Forwarded-For` hop). Health/metrics/docs exempt. `429` with an exact `Retry-After`.

| Path (under `/api/v1`) | Bucket | Key | Limit / min |
|---|---|---|---|
| `POST /chat`, `POST /chat/stream` | chat | user, else IP | 30 |
| `POST /documents/upload` | upload | user, else IP | 20 |
| `POST /auth/login`, `POST /auth/register` | login | IP | 10 |
| `POST /auth/refresh` | refresh | IP | 30 |
| everything else | default | user, else IP | 120 |

4. **Auth dependency** — `get_current_user` decodes the bearer (type `access`, `exp`/`iat`/`sub` required), loads the user, rejects inactive users.
5. **Exception mapping** — domain exceptions → HTTP in `main.py` ([table](#error-mapping)).

### 4.4 Document Ingestion Pipeline

```mermaid
sequenceDiagram
    autonumber
    participant FE as Frontend
    participant API as POST /documents/upload
    participant PG as Postgres
    participant RQ as Redis / RQ
    participant W as rq-worker
    participant QD as Qdrant

    FE->>API: multipart file
    API->>API: extension + MIME allow-list
    API->>API: stream to uploads/{user}/{doc}/ (1 MB chunks, size cap)
    API->>API: sniff first 1 KB (PDF/DOCX signature required, NUL bytes rejected in text)
    API->>API: SHA-256 → same user already has it? → 409 (directory removed)
    Note over API: any rejection deletes the saved directory
    API->>PG: INSERT document (pending, content_sha256)
    API->>RQ: enqueue job ingest-{doc_id} (Retry 3× at 10/60/300 s)
    API-->>FE: 202 + DocumentResponse
    loop poll
        FE->>API: GET /documents/{id}/status
    end
    RQ->>W: process_document_task(id) — own DB session
    W->>PG: status=processing (conditional: not deleting)
    W->>W: load → clean → split (800/120) → embed BGE (dense) + BM25 (sparse)
    W->>PG: re-read status — abort if deleting/gone
    W->>QD: delete points (user_id, doc_id), then upsert uuid5(doc_id, chunk) points
    W->>PG: status=completed, chunk_count (conditional) — else purge vectors
    Note over W,PG: any exception (incl. Qdrant down, zero chunks) → failed + error_message
```

```mermaid
stateDiagram-v2
    [*] --> pending: upload accepted
    pending --> processing: worker picks up
    pending --> failed: setup error (e.g. Qdrant down)
    processing --> completed: vectors stored
    processing --> failed: extraction / no chunks / embed / Qdrant error
    pending --> deleting: DELETE
    processing --> deleting: DELETE (ingestion aborts + purges)
    completed --> deleting: DELETE
    failed --> deleting: DELETE
    deleting --> [*]: vectors + files + row removed
    deleting --> deleting: side effect failed → 503, DELETE retryable
```

| Stage | Implementation | Notes |
|---|---|---|
| Load | `rag/loaders/*` | PDF per page; DOCX paragraphs + tables; TXT UTF-8 → latin-1; Markdown stripped; HTML via `HTMLParser`; CSV headers + rows |
| Clean | `rag/cleaners/text_cleaner.py` | NFKC, ligatures, control chars, de-hyphenation, whitespace |
| Split | `rag/splitters/text_splitter.py` | Recursive splitter, 800 chars / 120 overlap, page numbers preserved |
| Dense | `services/embedding_service.py` | BGE base, normalized, process-wide L1 LRU + optional Redis L2, process-wide encode lock |
| Sparse | `rag/sparse/bm25_encoder.py` | Identifier-aware tokens (`ERR-4021` kept whole + parts), stopwords, light stemming, blake2b → uint32 indices, BM25 TF saturation; IDF applied by Qdrant |
| Store | `repositories/vector_repository.py` | `uuid5(doc_id:chunk)` IDs, delete-before-upsert, batched upserts (256), retries on transport/5xx |

### 4.5 Chat / RAG Pipeline

```mermaid
flowchart TD
    Q["POST /chat · /chat/stream<br/>{message, conversation_id?}"] --> G["Guard: strip control chars, cap 2000<br/>HIGH injection → 400 · empty → 400"]
    G --> C["Resolve conversation (owned, else 404)<br/>load history: last 8 msgs, ≤ 4000 chars"]
    C --> RT{"QueryRouter"}
    RT -- "small talk" --> CHAT["Conversational prompt → Groq"]
    RT -- "everything else" --> RW["QueryRewriter (follow-ups only)<br/>fast model, 4 s, single attempt, falls back"]
    RW --> AC{"answer cache hit?<br/>(RAG_CACHE_ENABLED)"}
    AC -- hit --> PERSIST
    AC -- miss --> RET["Hybrid retrieval (user_id filter)<br/>dense ≥ 0.46 ⊕ BM25 → RRF<br/>sparse-only kept if dense ≥ 0.40"]
    RET --> RR["Optional rerank: 40 candidates → CE relevance ≥ 0.3 → top 4"]
    RR --> SC["Scan chunks for injection (audit log)"]
    SC --> CC["Compressor: RRF/CE order · dedupe ≥ 0.95 · 6000-char budget"]
    CC --> E{"relevant chunks?"}
    E -- "no, explicit doc question" --> REF["Deterministic refusal (no LLM)"] --> PERSIST
    E -- "no, general question" --> CHAT
    E -- yes --> PB["PromptBuilder: numbered sources [1..n]<br/>delimiters neutralized · cite-as-[n] rule"] --> LLM["Groq answer (retrying; stream not retried)"]
    LLM --> CIT["Parse [n] citations → keep cited sources<br/>(fallback: all, if none valid)"]
    CHAT --> PERSIST["Persist user + assistant messages<br/>retrieval_metadata = cited sources"]
    CIT --> PERSIST
    PERSIST --> OUT["{answer, sources[{…, citation}], conversation_id}<br/>or SSE token… → sources"]
```

- **Prompting** (`rag/chains/prompt_builder.py`): answers only from `<context>`; context is untrusted data; never reveal rules; exact refusal string; cite `[n]`. Each chunk is `<source id="n" document_id=… filename=… page=…>`. All untrusted text passes `neutralize_delimiters`, so documents can't close or forge the envelope.
- **Rewriting** (`rag/chains/query_rewriter.py`): triggered when history exists and the message is short or deictic ("what about the second one?"). The rewritten query is used for retrieval only; the answer prompt and cache key use the original. Output is sanitized and re-scanned by the injection guard; single attempt via `LLMService.complete_once`.
- **Citations** (`rag/chains/citations.py`): parses `[1]`, `[1, 3]`, `[1-2]`, `[1][2]` (code spans ignored, out-of-range dropped); sources keep their original numbers so inline markers stay valid.
- **SSE** (`POST /api/v1/chat/stream`): driven per event via `anyio.to_thread`, stops when the client disconnects.

```
data: {"type":"token","content":"Rotate the key monthly [2]."}
data: {"type":"sources","sources":[{"document_id":"…","filename":"secrets_standard.txt","page":null,"chunk_index":4,"citation":2}]}
```

`error` events (`LLM generation failed.` / `An unexpected error occurred.`) end the stream.

### 4.6 Query Routing

`ROUTING_MODE=retrieve_always` (default). `QueryRouter` is a pure function (no I/O, never reads `user_id`); `RAGService` makes the retrieval-gated decision.

| Message | Retrieval | Result |
|---|---|---|
| Small talk ("hi", "thanks!") | none | Conversational reply |
| General question, relevant chunks found | hybrid search | Grounded answer + cited sources |
| General question, nothing relevant | hybrid search | Conversational/general reply, no sources, not cached |
| Explicit doc reference ("my runbook…", `design.pdf`, "according to…", "what did I write…"), nothing relevant | hybrid search | Deterministic `INSUFFICIENT_CONTEXT_RESPONSE` (no LLM) |
| Short follow-up after a grounded answer | rewrite → search | Grounded, or refusal if nothing relevant |

`ROUTING_MODE=heuristic` restores the legacy regex-gated behavior (CHAT unless explicit signals).

### 4.7 Hybrid Retrieval

`VectorRepository.search(query_vector, user_id, *, query_text=None, …)`:

1. One `query_points` call with two `Prefetch` legs, both carrying the `user_id` filter: **dense** (cosine, `score_threshold`) and **sparse** (BM25, Qdrant `Modifier.IDF`), fused with **RRF**.
2. One dense lookup restricted to the fused IDs (`HasIdCondition`) to attach each hit's cosine.
3. `SearchResult.score` = dense cosine (calibrated, drives grounding); `rank_score` = RRF (drives order; the compressor sorts by it when set).
4. Sparse-only hits (dense below threshold) survive only if dense ≥ `HYBRID_SPARSE_ONLY_MIN_DENSE_SCORE` (0.40), which restores abstention on unanswerable questions.
5. Falls back to dense-only for legacy single-vector collections (logged), when `query_text` is absent, or when the query has no indexable terms. An empty hybrid collection returns `[]`.

**Measured** (`evals/`, 40 questions, k = 5, bge-base):

| Mode | Recall@5 | MRR | nDCG@5 | Abstention |
|---|---|---|---|---|
| Dense only | 0.933 | 0.856 | 0.875 | 0.800 |
| Hybrid | 0.967 | 0.917 | 0.930 | 0.800 |
| Hybrid + rerank | 0.967 | 0.967 | 0.967 | 0.800 |

### 4.8 Data Model

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    USERS ||--o{ CONVERSATIONS : owns
    USERS ||--o{ MESSAGES : "owns (denormalized)"
    USERS ||--o{ REFRESH_TOKENS : has
    CONVERSATIONS ||--o{ MESSAGES : contains
    REFRESH_TOKENS |o--o| REFRESH_TOKENS : replaced_by

    USERS {
        uuid id PK
        string username UK
        string email UK
        string hashed_password "bcrypt"
        bool is_active
        string role
        int failed_login_attempts
        timestamptz locked_until
        timestamptz last_login_at
    }
    DOCUMENTS {
        uuid id PK
        uuid user_id FK "CASCADE"
        string filename
        string file_type "pdf docx txt markdown html csv"
        string file_path
        int file_size_bytes
        string content_sha256 "dedup per user"
        string processing_status "pending processing completed failed deleting"
        int chunk_count
        text error_message
    }
    CONVERSATIONS {
        uuid id PK
        uuid user_id FK "CASCADE"
        string title
    }
    MESSAGES {
        uuid id PK
        uuid conversation_id FK "CASCADE"
        uuid user_id FK "CASCADE"
        string role "user assistant system"
        text content
        json retrieval_metadata "cited sources incl. citation n"
    }
    REFRESH_TOKENS {
        uuid id PK "= JWT jti"
        uuid user_id FK "CASCADE"
        uuid family_id "login session lineage"
        string token_hash UK "sha256(jti)"
        timestamptz expires_at
        timestamptz revoked_at
        uuid replaced_by_token_id FK
    }
```

Indexes: `documents(user_id, created_at)`, `documents(user_id, content_sha256)`, `messages(user_id, conversation_id)`, `messages(conversation_id, user_id, created_at)`, `refresh_tokens(user_id, revoked_at, expires_at)`, `refresh_tokens(family_id)`, uniques on username/email/token_hash.

**Qdrant** (`QDRANT_COLLECTION_NAME` may be a concrete collection or an **alias**):

```json
{
  "id": "uuid5(NAMESPACE, \"{document_id}:{chunk_index}\")",
  "vector": { "dense": [768 floats], "sparse": { "indices": [...], "values": [...] } },
  "payload": { "user_id": "…", "document_id": "…", "filename": "notes.pdf",
               "page_number": 3, "chunk_index": 12, "content": "…", "timestamp": "…" }
}
```

New collections: `user_id` keyword index with `is_tenant=True`, HNSW `payload_m=16, m=0` (every search is tenant-filtered), int8 scalar quantization, `on_disk_payload`. Keyword indexes on `document_id`, `filename`; integer on `page_number`, `chunk_index`. Startup and readiness validate the dense dimension.

### 4.9 Multi-Tenant Isolation

| Layer | Mechanism |
|---|---|
| Identity | `user_id` only from the verified JWT `sub` (`api/deps.py::get_current_user`) — never body/path/query. |
| Repositories | `get_by_id` disabled on document/conversation repos; only `get_by_id_for_user`. Messages filter on conversation *and* user. `deleting` documents are invisible. |
| Vectors | Every point carries `user_id`; search/delete/count always add a `user_id` `must` filter (both hybrid legs and the score lookup). Qdrant tenant index partitions the HNSW graph per user. |
| Dedup | SHA-256 duplicate detection is per user — identical files from different users never interact. |
| Files | `UPLOAD_DIR/{user_id}/{document_id}/`, sanitized filenames. |
| Caches | Answer cache key `sha256(user_id | question)`; embedding cache is content-addressed. |
| Rate limits | Per-user buckets for authenticated traffic. |
| Errors | Other users' resources → **404**, not 403. |
| Tests | `tests/test_cross_user_isolation.py`, IDOR checks in `tests/e2e_test.py`, CI on real Postgres (FKs enforced). |

### 4.10 Security Model

```mermaid
sequenceDiagram
    participant C as Browser
    participant A as /auth
    participant DB as Postgres
    C->>A: POST /login {email, password}
    A->>DB: verify (dummy bcrypt if unknown), lockout after 5 fails / 15 min
    A->>DB: INSERT refresh token (new family_id, sha256(jti))
    A-->>C: {access_token} + Set-Cookie refresh (HttpOnly, SameSite=Strict, Path=/api/v1/auth)
    Note over C: access token kept in memory only
    C->>A: POST /refresh (cookie, or JSON body for API clients)
    A->>DB: SELECT … FOR UPDATE presented token
    alt active
        A->>DB: rotate within family, revoke old (replaced_by)
        A-->>C: new access + rotated cookie
    else revoked/replaced, within 10 s grace
        A-->>C: 401 (no family revocation — double-fired tab)
    else revoked/replaced, outside grace (reuse = theft signal)
        A->>DB: revoke entire family
        A-->>C: 401
    end
    C->>A: POST /logout (bearer) — UI calls this before clearing state
    A->>DB: revoke all user tokens; clear cookie
```

| Concern | Control |
|---|---|
| Passwords | bcrypt; ≥ 12 chars; must not contain username/email local part; 72-byte limit enforced |
| Tokens | HS256 (PyJWT, explicit `algorithms`), `type` claim, required `exp`/`iat`/`sub`; production secret ≥ 32 chars and not a default; refresh stored as sha256(jti) only |
| Session theft | Refresh token never readable by JS; token families + reuse detection; frontend single-flight refresh; server logout on sign-out |
| Browser | CSP (`default-src 'self'`, `connect-src` = API origin, `frame-ancestors 'none'`, …), `rehype-sanitize`, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, `Permissions-Policy` |
| Brute force / abuse | Account lockout + IP login bucket + per-user chat/upload buckets |
| Uploads | Extension → MIME → content sniff (PDF/DOCX signatures required; binary-in-text rejected); size cap; per-user dedup; no orphan files |
| Prompt injection | Question regexes (HIGH → 400); context scan (audit); delimiter neutralization; strict system prompt; rewriter output re-scanned; generic 502 on LLM failure |
| Infrastructure | Redis `requirepass`, Qdrant API key, DB ports bound to 127.0.0.1, non-root containers, secrets only via `.env` interpolation |
| Supply chain | pip-audit (blocking), npm audit, Trivy, Dependabot |
| Data egress | Only the question, retrieved chunks, and recent history go to Groq (documented in `.env.example`) |

### 4.11 Caching & Resilience

| Mechanism | Behavior |
|---|---|
| Embedding model / cross-encoder | Process singletons (lock-guarded) |
| Embedding L1 | Process-wide LRU (4096); injected test models get private caches |
| Embedding L2 | Redis, 24 h (`EMBEDDING_REDIS_CACHE_ENABLED`) |
| Answer cache | Redis, 5 min (`RAG_CACHE_ENABLED`, off); DOCUMENT-path answers only; keyed on the original question |
| Redis circuit breaker | Cache ops never raise; cooldown after failure |
| Rate-limit fallback | In-memory per process when Redis is down |
| Retries | `utils/retry.py`: exponential backoff + jitter. Qdrant transport/5xx; Groq 429/5xx/timeouts (classified via the `LLMException` cause); 4xx never retried. Streaming and query rewriting are single-attempt. |
| Startup | Qdrant provisioning bounded (5 s), non-fatal; dimension mismatch reported by readiness |
| Shutdown | Close rate-limiter Redis, cache Redis, DB engine, Qdrant client |

### 4.12 Background Processing

`TASK_WORKER` selects how `process_document_task(document_id)` runs (always its own DB session, always a terminal error boundary):

| Mode | Mechanism | Durability | Use |
|---|---|---|---|
| `background` (default) | FastAPI `BackgroundTasks` | lost on crash | dev, tests |
| `pool` | daemon threads + bounded queue | lost on restart | single node |
| `rq` (**Compose**) | dedicated binary-safe Redis connection (`rq_connection()`), job id `ingest-{doc_id}` (dedup), `Retry(3, [10, 60, 300])`, 300 s timeout, auto-named workers | survives restarts; idempotent re-runs | production, multi-replica |

### 4.13 Observability

- **Metrics** (`/metrics`): HTTP (count, latency, in-flight, rejections by `rate_limit_<bucket>`), DB (latency, slow queries > 200 ms), Qdrant ops, embeddings (latency, cache tier hits), Redis, LLM, retries, ingestion (by status, per step), worker queue.
- **Logs**: JSON lines with `request_id`; RAG logs route, rewrite, refusal, citation fallback, injection matches, token-family revocations.
- **Health**: `/health`, `/health/live`; `/health/ready` checks DB, Qdrant (incl. collection dimension + point count), Redis (optional) → `503` when not ready.
- **Retrieval quality**: `python -m evals.run_retrieval_eval` (recall@k, MRR, nDCG, abstention) with `--fail-under` for CI gating.

### 4.14 Deployment Topology

```mermaid
flowchart LR
    U(["User"]) -->|":3000"| FE["frontend<br/>Next.js standalone<br/>CSP headers"]
    U -->|":8000 REST/SSE"| APP["app (non-root)<br/>uvicorn ×2 · TASK_WORKER=rq<br/>alembic upgrade on start"]
    APP --> PG[("postgres:15<br/>127.0.0.1:5432")]
    APP --> QD[("qdrant:v1.11.3 + API key<br/>127.0.0.1:6333")]
    APP --> RD[("redis:7 + requirepass<br/>127.0.0.1:6379")]
    APP --> UP[("upload_data")]
    RQ["rq-worker (same image)<br/>BLPOP on queue"] --> RD
    RQ --> PG & QD & UP
    APP -->|HTTPS| GROQ["Groq API"]
```

`app` and `rq-worker` share a YAML anchor (`x-app-base`: build, env, `UPLOAD_DIR=/app/storage/uploads`, depends_on). Compose refuses to start without `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, `QDRANT_API_KEY`. `NEXT_PUBLIC_API_URL` is baked into the frontend at build time.

### 4.15 Scaling & Bottlenecks

| Component | Scales by | Constraints |
|---|---|---|
| API | horizontal (stateless; tokens in cookie/memory) | each uvicorn worker loads BGE (~0.5–1 GB) — see roadmap: model server |
| Ingestion | more `rq-worker` replicas | CPU-bound embedding; workers need the shared upload volume |
| Qdrant | vertical → sharding/replication | tenant-partitioned HNSW + int8 quantization; reindex via versioned collections + alias swap |
| Postgres | pool 10 + overflow 20 per process | 2 inserts + 1 history read per chat turn |
| Groq | external limits | per-user chat bucket bounds cost; rewrite adds one small-model call on follow-ups |
| Redis | single node | optional for API; required for RQ |

Latency budget (DOCUMENT question): rewrite (follow-ups only, ≤ 4 s budget) + embed (~10–50 ms CPU) + hybrid search (2 round trips) + optional rerank (~50–200 ms) + Groq time-to-first-token.

### 4.16 Failure Modes

| Failure | Effect | Handling |
|---|---|---|
| Qdrant down at boot / collection dim mismatch | app starts; readiness 503 | ingestion marks documents `failed`; mismatch message says "reindex required" |
| Qdrant down at query | 5xx after retries | — |
| Redis down | no caches; per-process rate limits; RQ enqueue fails | circuit breaker + memory fallback |
| Groq error / timeout | 502 or SSE `error` | retries (non-stream); rewrite falls back to original query |
| Bad / duplicate upload | 415 / 413 / 400 / 409 | no files left behind |
| Worker crash mid-job | RQ retry (≤ 3) | idempotent: deterministic IDs + delete-before-upsert |
| Delete during ingestion | ingestion aborts and purges vectors | conditional status writes |
| Delete side effect fails | 503; row stays `deleting` (hidden) | DELETE is retryable — see roadmap: sweeper |
| Stolen refresh token replayed | whole token family revoked | user re-authenticates |

---

## Frontend

`frontend/` — client-rendered Next.js 16 App Router app branded **Memora**.

| Route | Purpose |
|---|---|
| `/` | Landing |
| `/login`, `/signup` | Auth forms (react-hook-form + zod) |
| `/dashboard` | Conversations sidebar · chat · document sidebar + upload dialog |
| `/settings` | Profile, theme |

- **Session**: access token in Zustand memory only; refresh token is an HttpOnly cookie. `auth-guard` restores the session on load via a silent `refreshSession()` before redirecting. One shared single-flight `refreshSession()` serves axios (`lib/api.ts`), SSE (`lib/chat-stream.ts`), and the guard. Sign-out calls `POST /auth/logout`, then resets auth/chat/document stores.
- **Chat**: `fetch` + `ReadableStream` SSE parser with abort; `[n]` markers render as accessible "Source n" buttons that scroll to and highlight the matching numbered source card (remark plugin, `rehype-sanitize`, no raw HTML).
- **Documents**: upload with progress, status polling (stops after 3 consecutive failures).
- **Security headers**: CSP and friends from `next.config.ts`.

> Next.js 16 has breaking changes — read `frontend/AGENTS.md` before modifying frontend code.

---

## API Reference

All routes under `/api/v1` unless noted. Interactive docs: `/docs`, `/redoc`.

### Auth

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/auth/register` | — | `{username, email, password}` → `201 UserResponse` |
| POST | `/auth/login` | — | `{email, password}` → `{access_token, refresh_token, token_type}` + refresh cookie |
| POST | `/auth/refresh` | cookie or body | optional `{refresh_token}`; rotates within the family; reuse → family revoked |
| POST | `/auth/logout` | Bearer | `204`; revokes all refresh tokens, clears cookie |

Browser clients should ignore the `refresh_token` field in JSON (kept for API clients and the e2e scripts).

### Users

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/users/profile` | Bearer | Current user |

### Documents

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/documents/upload` | Bearer | multipart `file` → `202` (`pending`); `409` if the same user already has this file |
| GET | `/documents?limit&offset` | Bearer | paginated, newest first (hides `deleting`) |
| GET | `/documents/{id}` | Bearer | metadata |
| GET | `/documents/{id}/status` | Bearer | `processing_status`, `chunk_count`, `error_message` |
| DELETE | `/documents/{id}` | Bearer | `204`; `503` if vector/file cleanup failed (retry the DELETE) |

### Chat & Conversations

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/chat` | Bearer | `{message, conversation_id?}` → `{answer, sources[{document_id, filename, page, chunk_index, citation}], conversation_id}` |
| POST | `/chat/stream` | Bearer | same request; SSE `token` / `sources` / `error` |
| GET | `/conversations?limit&offset` | Bearer | paginated |
| GET | `/conversations/{id}` | Bearer | conversation + messages (`retrieval_metadata` incl. `citation`) |
| GET | `/conversations/{id}/messages` | Bearer | paginated messages |
| DELETE | `/conversations/{id}` | Bearer | `204`, cascades messages |

### Config & Infrastructure

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/config/upload` | `{max_upload_size_mb, allowed_extensions}` |
| GET | `/health`, `/health/live` | liveness |
| GET | `/health/ready` | DB, Qdrant (dimension, points), Redis; `503` if not ready |
| GET | `/metrics` | Prometheus |

### Error mapping

| Domain exception | HTTP |
|---|---|
| `UserAlreadyExistsException`, `DuplicateDocumentException` | 409 |
| `InvalidCredentialsException`, `InvalidTokenException`, `TokenExpiredException` | 401 |
| `InactiveUserException` | 403 |
| `UserNotFoundException`, `DocumentNotFoundException`, `ConversationNotFoundException` | 404 |
| `PromptInjectionException`, `InvalidQuestionException`, `EmptyFileException` | 400 |
| `FileTooLargeException` | 413 |
| `UnsupportedFileTypeException` | 415 |
| rate limit | 429 + `Retry-After` |
| `LLMException` | 502 (generic) |
| `DocumentDeletionFailedException` | 503 |
| other `AppException` | 400 (generic) |

---

## Configuration

All settings live in `src/core/config.py` (pydantic-settings, `.env`, case-sensitive); `.env.example` documents them.

| Group | Variables (defaults) |
|---|---|
| App | `APP_NAME`, `APP_ENV` (`development`), `DEBUG`, `API_V1_PREFIX`, `LOG_LEVEL`, `LOG_FORMAT` (`json`) |
| Postgres | `POSTGRES_*`, `DATABASE_URL`, `DB_POOL_SIZE` (10), `DB_MAX_OVERFLOW` (20), `DB_SLOW_QUERY_THRESHOLD_MS` (200) |
| Auth | `JWT_SECRET_KEY` (**required**), `JWT_ALGORITHM` (HS256), `ACCESS_TOKEN_EXPIRE_MINUTES` (15), `REFRESH_TOKEN_EXPIRE_DAYS` (7), `MAX_FAILED_LOGIN_ATTEMPTS` (5), `ACCOUNT_LOCK_MINUTES` (15), `REFRESH_REUSE_GRACE_SECONDS` (10), `AUTH_REFRESH_COOKIE_NAME` (`memora_refresh_token`), `AUTH_COOKIE_SECURE` (true) |
| HTTP | `CORS_ORIGINS`, `PROPAGATE_REQUEST_ID`, `REQUEST_ID_HEADER` |
| Rate limiting | `RATE_LIMIT_ENABLED`, `RATE_LIMIT_DEFAULT_LIMIT` (120), `RATE_LIMIT_LOGIN_LIMIT` (10), `RATE_LIMIT_REFRESH_LIMIT` (30), `RATE_LIMIT_CHAT_LIMIT` (30), `RATE_LIMIT_UPLOAD_LIMIT` (20), `*_WINDOW_SECONDS` (60), `RATE_LIMIT_TRUSTED_PROXY_COUNT` (0) |
| Redis | `REDIS_ENABLED`, `REDIS_URL`, `REDIS_PASSWORD` (compose), `REDIS_SOCKET_TIMEOUT_SECONDS`, `CACHE_ENABLED`, `CACHE_TTL_SECONDS` |
| Retry | `RETRY_MAX_ATTEMPTS` (3), `RETRY_BACKOFF_BASE_SECONDS` (0.2), `RETRY_MAX_DELAY_SECONDS` (5), `RETRY_JITTER` |
| Storage | `UPLOAD_DIR`, `MAX_UPLOAD_SIZE_MB` (25) |
| Qdrant | `QDRANT_HOST/PORT`, `QDRANT_API_KEY`, `QDRANT_USE_HTTPS`, `QDRANT_COLLECTION_NAME` (`documents_kb`, may be an alias), `QDRANT_UPSERT_BATCH_SIZE` (256), `QDRANT_TIMEOUT_SECONDS`, `QDRANT_TENANT_OPTIMIZED` (true), `QDRANT_QUANTIZATION` (true), `STARTUP_QDRANT_TIMEOUT_SECONDS` (5) |
| Hybrid search | `HYBRID_SEARCH_ENABLED` (true), `HYBRID_SPARSE_ONLY_MIN_DENSE_SCORE` (0.40), `SPARSE_BM25_K1`, `SPARSE_BM25_B`, `SPARSE_AVG_DOC_LENGTH` (120) |
| Embeddings | `EMBEDDING_MODEL_NAME` (`BAAI/bge-base-en-v1.5`), `EMBEDDING_DIMENSION` (768), `EMBEDDING_BATCH_SIZE` (32), `EMBEDDING_CACHE_SIZE` (4096), `EMBEDDING_DEVICE`, `EMBEDDING_REDIS_CACHE_*` |
| Chunking | `CHUNK_SIZE` (800), `CHUNK_OVERLAP` (120) |
| LLM | `GROQ_API_KEY`, `GROQ_MODEL` (`openai/gpt-oss-120b`), `GROQ_MAX_TOKENS` (1024), `GROQ_TEMPERATURE` (0.2), `GROQ_TIMEOUT_SECONDS` (60) |
| Routing & rewrite | `ROUTING_MODE` (`retrieve_always` / `heuristic`), `QUERY_REWRITE_ENABLED` (true), `QUERY_REWRITE_MODEL` (`llama-3.1-8b-instant`), `QUERY_REWRITE_TIMEOUT_SECONDS` (4), `QUERY_REWRITE_MAX_TOKENS` (64) |
| Retrieval & rerank | `RETRIEVAL_TOP_K` (8), `RETRIEVAL_SCORE_THRESHOLD` (0.46, tuned for BGE), `RERANK_ENABLED` (false), `RERANK_MODEL_NAME`, `RERANK_TOP_K` (4), `RERANK_CANDIDATES` (40), `RERANK_CANDIDATE_SCORE_FLOOR` (0.2), `RERANK_SCORE_THRESHOLD` (0.3) |
| Context / history | `CONTEXT_MAX_CHARACTERS` (6000), `CONTEXT_DEDUPE_THRESHOLD` (0.95), `CONVERSATION_HISTORY_LIMIT` (8), `CONVERSATION_HISTORY_MAX_CHARACTERS` (4000), `MAX_QUESTION_LENGTH` (2000) |
| Answer cache | `RAG_CACHE_ENABLED` (false), `RAG_CACHE_TTL_SECONDS` (300) |
| Workers | `TASK_WORKER` (`background`/`pool`/`rq`), `WORKER_CONCURRENCY`, `WORKER_QUEUE_MAXSIZE`, `RQ_QUEUE_NAME`, `RQ_DEFAULT_TIMEOUT` (300), `RQ_MAX_RETRIES` (3), `RQ_RESULT_TTL` |
| Observability | `METRICS_ENABLED`, `METRICS_PATH`, `STARTUP_WARMUP` |
| Frontend | `NEXT_PUBLIC_API_URL` (build time) |

---

## Testing, Evals & CI

| Suite | Command | Needs |
|---|---|---|
| Unit + integration | `pytest -q` | nothing (SQLite in-memory, fake models, in-process / mocked Qdrant) |
| Same suite on Postgres | `TEST_DATABASE_URL=postgresql+psycopg2://… pytest -q` | Postgres (FKs enforced) |
| Live integration | `pytest --run-live tests/test_live_integration.py` | Qdrant + model weights |
| Retrieval eval | `python -m evals.run_retrieval_eval --k 5 [--hybrid] [--rerank] [--fail-under 0.9]` | model weights (in-process Qdrant) |
| Benchmarks | `pytest benchmarks/ --benchmark-only [--run-live]` | optional live |
| E2E smoke | `python tests/e2e_test.py` / `python tests/e2e_hybrid_rag.py` | running stack |
| Frontend | `cd frontend && npm run lint && npx tsc --noEmit && npm run build` | Node 20 |
| Lint | `ruff check src tests alembic benchmarks evals` | ruff |

**CI** (`.github/workflows/ci.yml`, cancels superseded runs, least-privilege permissions): `backend` (ruff, pyright non-blocking, pytest), `postgres` (service containers; alembic upgrade → downgrade base → upgrade; pytest on Postgres), `frontend` (lint, tsc, build), `security` (pip-audit blocking with `.github/security/pip-audit-ignore.txt`, npm audit, Trivy → SARIF), `docker` (build both images). Dependabot covers pip, npm, Actions, Docker.

Windows note: set `PYTHONIOENCODING=utf-8` for e2e scripts. On machines with Application Control blocking virtualenvs, see `CLAUDE.md` → "Windows test env".

---

## Operations Runbook

| Task | How |
|---|---|
| Reindex (model change, enable hybrid on a legacy collection) | `python -m src.vectorstore.reindex --version v2` (creates `<base>_v2`, re-embeds all completed documents, idempotent) → verify → `--swap` atomically points the alias at it. If `QDRANT_COLLECTION_NAME` is still a concrete collection, do a one-off migration to an alias first (see `collection_manager.py` docstring). |
| Tune retrieval | Change thresholds/flags, run `python -m evals.run_retrieval_eval --hybrid [--rerank]`, compare with `evals/README.md` baselines. |
| Stuck `deleting` documents | Re-issue `DELETE /documents/{id}` (idempotent). |
| Rotate secrets | `JWT_SECRET_KEY` (logs everyone out), `REDIS_PASSWORD`, `QDRANT_API_KEY`, `POSTGRES_PASSWORD` in `.env`, then `docker compose --env-file ../.env up -d`. |
| Scale ingestion | `docker compose --env-file ../.env up -d --scale rq-worker=3` |

---

## Project Structure

```
.
├── src/
│   ├── main.py                      # app factory, middleware, exception mapping, lifespan, health/metrics
│   ├── api/{deps.py, v1/{router.py, endpoints/, schemas/}}
│   ├── core/                        # config, security (PyJWT), rate_limiter (async), redis_client, metrics, logging, health, exceptions, constants
│   ├── db/                          # engine, sessions, slow-query hooks, base_class (model registry)
│   ├── models/                      # User, Document, Conversation, Message, RefreshToken
│   ├── repositories/                # ownership-scoped SQL repos + VectorRepository (hybrid)
│   ├── services/                    # auth, document, ingestion, embedding, llm, conversation, rag
│   ├── rag/
│   │   ├── chains/                  # injection_guard, intent_classifier, query_router, query_rewriter, prompt_builder, citations
│   │   ├── sparse/                  # BM25 sparse encoder
│   │   ├── loaders/ cleaners/ splitters/ context/ rerankers/
│   ├── vectorstore/                 # client, collection/alias management, reindex CLI
│   ├── workers/                     # pool.py, rq_worker.py (dedicated RQ connection)
│   └── utils/                       # retry, file_utils, timing
├── alembic/versions/                # 0001–0009
├── evals/                           # corpus/, datasets/, metrics.py, run_retrieval_eval.py, README.md
├── frontend/src/{app, components, lib, stores, types}
├── docker/                          # Dockerfile, Dockerfile.frontend, docker-compose.yml, entrypoint.sh
├── .github/                         # workflows/ci.yml, dependabot.yml, security/pip-audit-ignore.txt
├── tests/ benchmarks/
├── pyproject.toml · uv.lock · requirements*.txt
├── PROJECT_RULES.md
└── CLAUDE.md                        # AI-agent guide
```

---

## Migration History

| # | Description |
|---|---|
| 0001 | `users`; enables `pgcrypto` |
| 0002 | `documents` |
| 0003 | index `(user_id, created_at)` on documents |
| 0004 | auth hardening: role, lockout columns, `refresh_tokens` |
| 0005 | `conversations`, `messages` |
| 0006 | `messages.retrieval_metadata` |
| 0007 | index `(conversation_id, user_id, created_at)` on messages |
| 0008 | `documents.content_sha256` + index `(user_id, content_sha256)`; downgrade maps `deleting` → `failed` |
| 0009 | `refresh_tokens.family_id` (backfilled) + index |

CI verifies `upgrade head → downgrade base → upgrade head` on Postgres 15.

---

## Architecture Review & Improvement Roadmap

### Delivered

| Pass | Delivered |
|---|---|
| Hardening (2026-12-16) | Ingestion terminal error boundaries; history-aware routing fix; SSE off the event loop; model singletons; delimiter neutralization; strict upload sniffing; dedicated RQ connection; compose rq/volume/creds; logout revocation |
| Roadmap wave 1 | Retrieve-always routing (#1) · idempotent ingestion + per-user dedup (#2) · CI + Dependabot (#3) · token families, reuse detection, single-flight refresh (#4) · rerank pipeline tuning (#5) · two-phase deletes (#6) · HttpOnly refresh cookie, in-memory access token, CSP (#7) · retrieval eval harness (#8a) · async atomic per-user rate limiting (#9) · Qdrant tenant index, quantization, aliases, dim checks (#11) · Redis/Qdrant auth, localhost-bound ports, egress note (#15) |
| Roadmap wave 2 | Hybrid BM25 + dense RRF retrieval with tuned sparse-only gate, reindex CLI (#8) · history-aware query rewriting (#8) · numbered citations returning cited sources only, clickable in the UI (#8) · Groq retry classification fix · dependency security upgrades (PyJWT replaces python-jose) |

### Target architecture (next)

```mermaid
flowchart LR
    B["Browser"] --> GW["TLS reverse proxy"]
    GW --> API["FastAPI (no torch)<br/>OTel tracing · request deadlines"]
    API --> EMB["Model server (TEI / Infinity)<br/>BGE + cross-encoder"]
    API --> QD[("Qdrant cluster<br/>hybrid, tenant-partitioned")]
    API --> PG[("Postgres + RLS<br/>outbox · retention")]
    API --> RD[("Redis")]
    API --> LLM["LLM gateway<br/>cost tracking · fallback provider"]
    API --> OBJ[("Object storage<br/>presigned uploads")]
    PG -- outbox --> W["Workers"] --> EMB & QD & OBJ
    W --> REC["Reconciler + deleting-sweeper"]
    EVAL["Evals in CI (larger dataset, faithfulness)"] -.-> API
```

### Open roadmap

| # | Item | Why | Impact | Effort |
|---|---|---|---|---|
| 10 | **Model server** (TEI/Infinity) for embeddings + rerank; API image drops torch | each uvicorn worker loads BGE (~0.5–1 GB) | H | M |
| 12 | **Object storage + Postgres RLS** — S3/MinIO uploads with presigned PUT; RLS via `SET LOCAL app.user_id` and a non-owner role | local volume couples API and workers; isolation is application-only | M | M |
| 13 | **Data hygiene** — `kb_version` in answer-cache keys; JSONB `retrieval_metadata` with references only; retention + account erasure; conversations ordered by `updated_at` | stale cache after upload/delete; snippet duplication | M | M |
| 14 | **Tracing & RAG quality signals** — OpenTelemetry spans (guard → rewrite → embed → search → rerank → LLM → persist) into RQ jobs; top-1 score, refusal rate, route split, token cost | metrics exist, no traces | M | M |
| 16 | **Deleting sweeper + reconciler** — periodic job finishing stuck `deleting` rows and diffing Postgres ↔ Qdrant ↔ disk | recovery currently needs a client re-DELETE | M | S |
| 17 | **Eval depth** — grow the dataset (≥ 200 Qs incl. real user queries), add answer faithfulness/citation-precision judged by an LLM, gate CI with `--fail-under` | 40-question set; differences < 0.05 are noise | H | M |
| 18 | **CSP nonces** — replace `'unsafe-inline'` scripts with Next.js nonce-based CSP | current CSP allows inline scripts | M | S |
| 19 | **Atomic per-user dedup** — partial unique index `(user_id, content_sha256) WHERE status NOT IN ('failed','deleting')` | concurrent identical uploads can both pass the service check | L | S |
| 20 | **Cross-site deployments** — configurable `SameSite`/cookie domain or a same-origin API proxy route in Next.js | `SameSite=Strict` requires same-site frontend/API | M | S |
