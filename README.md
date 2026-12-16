# Memora — Multi-User RAG "Second Brain"

Memora is a multi-tenant personal knowledge platform. Users upload documents; the backend extracts, cleans, chunks, and embeds them into a vector store; a chat interface answers questions **grounded only in that user's documents**, with source citations, streamed token-by-token.

- **Backend** (`src/`, codename *Second Brain*): FastAPI · PostgreSQL · Qdrant · sentence-transformers · Groq LLM · Redis / RQ · Prometheus
- **Frontend** (`frontend/`): Next.js 16 (App Router) · React 19 · Zustand · Tailwind 4
- **Infra** (`docker/`): 6-service Docker Compose stack

---

## Table of Contents

1. [Features](#features)
2. [Tech Stack](#tech-stack)
3. [Quick Start](#quick-start)
4. [System Design](#system-design)
   - [Architecture Overview](#41-architecture-overview)
   - [Backend Layering](#42-backend-layering)
   - [Request Lifecycle](#43-request-lifecycle)
   - [Ingestion Pipeline](#44-document-ingestion-pipeline)
   - [Chat / RAG Pipeline](#45-chat--rag-pipeline)
   - [Query Routing](#46-query-routing)
   - [Data Model](#47-data-model)
   - [Multi-Tenant Isolation](#48-multi-tenant-isolation)
   - [Security Model](#49-security-model)
   - [Caching & Resilience](#410-caching--resilience)
   - [Background Processing](#411-background-processing)
   - [Observability](#412-observability)
   - [Deployment Topology](#413-deployment-topology)
   - [Scaling & Bottlenecks](#414-scaling--bottlenecks)
   - [Failure Modes](#415-failure-modes)
5. [Frontend](#frontend)
6. [API Reference](#api-reference)
7. [Configuration](#configuration)
8. [Testing](#testing)
9. [Project Structure](#project-structure)
10. [Migration History](#migration-history)
11. [Architecture Review & Improvement Roadmap](#architecture-review--improvement-roadmap)

---

## Features

- **Private knowledge base per user**: upload PDF, DOCX, TXT, Markdown, HTML, and CSV (≤ 25 MB by default).
- **Async ingestion**: extract → clean → chunk → embed → index, with status polling (`pending → processing → completed | failed`).
- **Grounded chat**: semantic retrieval scoped to the caller, context compression, citations (filename, page, chunk), and a deterministic refusal when nothing relevant is found. The LLM is never called with empty context.
- **Hybrid routing**: small talk and general questions go straight to the LLM; document-referencing questions run the full RAG pipeline.
- **Streaming answers** over Server-Sent Events, with persistent multi-turn conversations.
- **Hardened auth**: bcrypt, short-lived JWT access tokens, rotating refresh tokens (only hashed `jti` stored), account lockout, protection against user enumeration.
- **Defense in depth**: tenant isolation at every layer, 3-layer upload validation, prompt-injection guard, rate limiting, security headers.
- **Production plumbing**: Prometheus metrics, structured JSON logs with request IDs, liveness/readiness probes, retry with jittered backoff, a Redis circuit breaker, and three pluggable worker backends.

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI 0.115, Pydantic 2.9 / pydantic-settings, Uvicorn 0.30 |
| Relational DB | PostgreSQL 15, SQLAlchemy 2.0 (sync, psycopg2), Alembic 1.13 |
| Vector store | Qdrant 1.11 (single collection, cosine, 768-d, payload-indexed) |
| Embeddings | sentence-transformers 3.1 · `BAAI/bge-base-en-v1.5` (CPU torch in Docker) |
| Reranking (optional) | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Groq API (`openai/gpt-oss-120b` by default) |
| Cache / rate limit / queue | Redis 7, RQ |
| Document parsing | pypdf, python-docx, stdlib HTML/CSV parsers |
| Observability | prometheus-client, JSON logging, request-ID context vars |
| Frontend | Next.js 16.3, React 19.2, Zustand 5, axios, react-hook-form + zod, react-markdown + rehype-sanitize, Tailwind 4, shadcn / base-ui |
| Containers | Multi-stage Dockerfiles (non-root backend, standalone Next.js output) |

---

## Quick Start

### Option A — Full stack in Docker

```bash
cp .env.example .env        # set GROQ_API_KEY, a 32+ char JWT_SECRET_KEY, POSTGRES_PASSWORD
cd docker
docker compose --env-file ../.env up --build -d   # --env-file is required (postgres creds are interpolated)
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| API + Swagger | http://localhost:8000/docs |
| Metrics | http://localhost:8000/metrics |
| Qdrant dashboard | http://localhost:6333/dashboard |

Migrations run automatically via `docker/entrypoint.sh` (`alembic upgrade head`). The first chat or upload downloads embedding weights (~440 MB) unless `STARTUP_WARMUP=true`.

### Option B — Local development

```bash
# 1. Infrastructure only
cp .env.example .env                            # GROQ_API_KEY, JWT_SECRET_KEY, POSTGRES_PASSWORD
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant redis

# 2. Backend (pyproject.toml + uv.lock mirror requirements*.txt)
uv sync                                         # on Linux, install CPU torch first to avoid CUDA wheels
alembic upgrade head
uvicorn src.main:app --reload                   # http://localhost:8000

# 3. Frontend
cd frontend
npm ci
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1 npm run dev   # http://localhost:3000
```

To use Redis features locally, set `REDIS_ENABLED=true` (plus `CACHE_ENABLED`, `EMBEDDING_REDIS_CACHE_ENABLED`, or `RAG_CACHE_ENABLED` as needed).

---

## System Design

### 4.1 Architecture Overview

```mermaid
flowchart LR
    subgraph Client
        B["Browser<br/>Next.js SPA (Memora)"]
    end

    subgraph API["FastAPI app (uvicorn x2)"]
        MW["Middleware chain<br/>CORS · security headers · request-ID<br/>metrics · rate limit"]
        R["v1 routers<br/>auth · users · documents · chat · config"]
        S["Services<br/>Auth · Document · Ingestion · RAG<br/>Embedding · LLM · Conversation"]
        REPO["Repositories<br/>(user-scoped)"]
        WP["Worker pool<br/>(TASK_WORKER=pool, single node)"]
    end

    RQW["RQ worker<br/>(TASK_WORKER=rq — Compose default)"]
    PG[("PostgreSQL<br/>users · documents · conversations<br/>messages · refresh_tokens")]
    QD[("Qdrant<br/>documents_kb<br/>768-d cosine")]
    RD[("Redis<br/>rate limits · caches · RQ")]
    FS[("Upload volume<br/>uploads/{user}/{doc}/")]
    GQ["Groq LLM API"]
    HF["HF model weights<br/>BGE + cross-encoder"]

    B -- "REST + SSE (JWT bearer)" --> MW --> R --> S --> REPO
    REPO --> PG
    REPO --> QD
    S --> RD
    S --> GQ
    S --> FS
    S -. lazy load .-> HF
    S -- dispatch --> WP
    S -- enqueue --> RD --> RQW
    WP --> S
    RQW --> PG & QD & FS
```

**Key design choices**

| Decision | Rationale |
|---|---|
| Single Qdrant collection with a `user_id` payload filter, not one collection per user | Scales to many tenants without per-collection overhead. Isolation is enforced in one module (`VectorRepository`) and backed by keyword payload indexes. |
| Sync SQLAlchemy + sync endpoints (FastAPI threadpool) | Embedding, PDF parsing, and the Groq SDK are blocking anyway. Keeps the code simple and testable on SQLite. |
| Embedding runs in-process (sentence-transformers), not via an API | No per-token cost and no data egress for user documents. The model is a process-wide singleton. |
| LLM is external (Groq) | Low-latency inference without GPUs. Only the question, retrieved chunks, and history leave the system. |
| Domain exceptions → central HTTP mapping | Services and repositories know nothing about HTTP, so they can be reused from workers. |
| Pluggable dispatcher (`background` / `pool` / `rq`) | One `process_document_task(document_id)` entry point; choose durability vs. simplicity per deployment. Compose runs `rq`. |
| Heavy models are process singletons | BGE embedder (+ shared L1 cache and encode lock) and cross-encoder are loaded once per process, never per request. |

### 4.2 Backend Layering

```mermaid
flowchart TB
    E["api/v1/endpoints<br/>thin controllers, Pydantic schemas"] --> D["api/deps.py<br/>DI + get_current_user (sole identity source)"]
    D --> SV["services/<br/>business logic, raises domain exceptions"]
    SV --> RP["repositories/<br/>SQLAlchemy (ownership-scoped) + VectorRepository (Qdrant)"]
    SV --> RAG["rag/<br/>loaders · cleaners · splitters · guard · router · prompt · compressor · rerankers"]
    RP --> M["models/ (ORM)"]
    RP --> VS["vectorstore/ (client singleton, collection provisioning)"]
    SV --> CORE["core/<br/>config · security · redis · rate limiter · metrics · logging"]
    MAIN["main.py<br/>exception → HTTP mapping, middleware, lifespan"] --> E
```

Rules (see also `PROJECT_RULES.md`): routes never touch the DB directly; services never raise `HTTPException`; all configuration comes from `core/config.py::settings`.

### 4.3 Request Lifecycle

Middleware runs outermost → innermost:

```
CORS → security headers → request-ID + access log → Prometheus metrics → rate limiter → router → dependency graph → handler
```

1. **Request ID**: honors an incoming `X-Request-ID` (≤ 128 chars) when `PROPAGATE_REQUEST_ID=true`, otherwise mints a UUID. It is stored in a `ContextVar`, so every log line carries it, and it is echoed in the response header.
2. **Metrics**: paths are normalized (UUIDs collapsed) to bound label cardinality. Tracks in-flight requests, totals, and latency histograms.
3. **Rate limiting**: fixed window per client identity. Uses Redis `INCR`+`EXPIRE` and falls back to in-process memory if Redis is down. `/auth/*` gets 10 req/min; everything else gets 120 req/min. Health, metrics, and docs paths are exempt. Returns `429` with `Retry-After`.
4. **Auth dependency**: `get_current_user` decodes the bearer token (type must be `access`; `exp`/`iat`/`sub` required), loads the user, and rejects inactive users.
5. **Exception mapping**: domain exceptions become HTTP responses in `main.py` (see [error table](#error-mapping)).

### 4.4 Document Ingestion Pipeline

```mermaid
sequenceDiagram
    autonumber
    participant FE as Frontend
    participant API as POST /documents/upload
    participant FU as file_utils
    participant PG as Postgres
    participant W as Dispatcher (bg / pool / rq)
    participant ING as IngestionService
    participant EMB as EmbeddingService
    participant QD as Qdrant

    FE->>API: multipart file (JWT)
    API->>FU: validate extension allow-list + MIME
    API->>FU: stream to uploads/{user}/{doc}/name (1 MB chunks, size cap)
    API->>FU: content sniff (PDF/DOCX signature required, NUL bytes rejected in text)
    Note over API,FU: any validation failure deletes the saved directory (no orphans)
    API->>PG: INSERT document (status=pending)
    API->>W: dispatch(document_id) — RQ job id ingest-{id}, Retry x3
    API-->>FE: 202 Accepted + DocumentResponse
    loop every few seconds
        FE->>API: GET /documents/{id}/status
    end
    W->>ING: process_document_task(id) - own DB session
    ING->>PG: status=processing
    ING->>ING: loader.load() → pages
    ING->>ING: clean (NFKC, ligatures, de-hyphenate, whitespace) → split (800/120)
    ING->>EMB: embed_documents(chunks) - batch 32, cache, dedup
    ING->>QD: upsert batches of 256 points {user_id, document_id, filename, page, chunk_index, content, timestamp}
    ING->>PG: status=completed, chunk_count=N
    Note over ING,PG: any exception (incl. Qdrant unreachable or zero chunks) → status=failed + error_message (≤ 2000 chars)
```

```mermaid
stateDiagram-v2
    [*] --> pending: upload accepted
    pending --> processing: worker picks up
    processing --> completed: vectors stored
    pending --> failed: setup error (e.g. Qdrant down)
    processing --> failed: extraction / no chunks / embedding / Qdrant error
    completed --> [*]: DELETE (rows + vectors + files)
    failed --> [*]: DELETE
```

| Stage | Implementation | Notes |
|---|---|---|
| Load | `rag/loaders/*` via `loader_factory` | PDF per page (pypdf); DOCX paragraphs + tables; TXT UTF-8 → latin-1 fallback; Markdown stripped of fences/images/HTML; HTML via stdlib `HTMLParser`; CSV headers + rows as text |
| Clean | `rag/cleaners/text_cleaner.py` | 7 steps: NFKC, ligatures, control chars, de-hyphenation, whitespace normalization |
| Split | `rag/splitters/text_splitter.py` | Vendored recursive character splitter (`\n\n`, `\n`, `. `, ` `, hard cut), `CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`, page numbers preserved |
| Embed | `services/embedding_service.py` | BGE base, normalized vectors, in-call dedup, process-wide L1 LRU + optional Redis L2 cache, process-wide encode lock |
| Store | `repositories/vector_repository.py` | Random UUID point IDs, batched upserts, retries on transport/5xx errors |

### 4.5 Chat / RAG Pipeline

```mermaid
flowchart TD
    Q["POST /chat or /chat/stream<br/>{message, conversation_id?}"] --> G["PromptInjectionGuard<br/>strip control chars · cap 2000 chars<br/>9 HIGH patterns → 400"]
    G --> C["Resolve conversation<br/>(get_by_id_for_user → 404 if not owned)"]
    C --> H["Load history<br/>last 8 messages, ≤ 4000 chars"]
    H --> RT{"QueryRouter"}
    RT -- CHAT --> CP["Conversational prompt<br/>(history + question, no context)"] --> LLM1["Groq complete / stream"]
    RT -- DOCUMENT --> AC{"RAG answer cache?<br/>(RAG_CACHE_ENABLED)"}
    AC -- hit --> PERSIST
    AC -- miss --> EQ["embed_query<br/>(BGE query instruction prefix)"]
    EQ --> VS["Qdrant search<br/>filter user_id · top_k 8 · score ≥ 0.46"]
    VS --> RR["Rerank (optional cross-encoder → top 4;<br/>score := sigmoid(CE logit))"]
    RR --> SC["Scan chunks for injection (audit log only)"]
    SC --> CC["ContextCompressor<br/>sort by score · dedupe ≥ 0.95 · 6000 char budget"]
    CC --> E{"any chunks?"}
    E -- no --> REF["Deterministic refusal<br/>(LLM not called)"] --> PERSIST
    E -- yes --> PB["PromptBuilder<br/>strict system prompt · context in source tags<br/>delimiters neutralized in all untrusted text"] --> LLM2["Groq complete / stream<br/>(retry on 429/5xx/timeouts, non-stream only)"]
    LLM1 --> PERSIST["Persist user + assistant messages<br/>(assistant.retrieval_metadata = sources)"]
    LLM2 --> PERSIST
    PERSIST --> OUT["ChatResponse {answer, sources[], conversation_id}<br/>or SSE token… → sources"]
```

**Prompt construction** (`rag/chains/prompt_builder.py`): the system prompt requires answers *only* from `<context>`, treats context as **untrusted data**, forbids revealing the rules, and mandates an exact refusal string. Each chunk is wrapped as `<source document_id=… filename=… page=… score=…>`. History goes in `<history>` and the question in `<question>`. All untrusted text (chunk content, filenames, history, question) passes through `neutralize_delimiters`, so a document containing `</context>` cannot close the envelope.

**SSE protocol** (`POST /api/v1/chat/stream`, `text/event-stream`). The synchronous pipeline is driven one event at a time in a worker thread (`anyio.to_thread`), so streams never block the event loop:

```
data: {"type":"token","content":"The "}
data: {"type":"token","content":"runbook says…"}
data: {"type":"sources","sources":[{"document_id":"…","filename":"runbook.pdf","page":3,"chunk_index":12}]}
```

`error` events (`{"type":"error","content":"LLM generation failed."}`) end the stream. The exchange is persisted after the last token and before the `sources` event. The server stops generating if the client disconnects.

### 4.6 Query Routing

`rag/chains/query_router.py` is a pure, deterministic function. It makes no I/O, no LLM call, and never reads `user_id`. The default is deliberately **CHAT**:

| # | Rule | Route | Examples |
|---|---|---|---|
| 1 | Entire message is small talk (`intent_classifier.is_conversational`, exact-phrase set) | CHAT | "hi", "thanks!", "good morning" |
| 2 | Explicit document signal: possessive + doc noun, file extension, attribution phrase (`according to`, `as per`, `based on`, `from`, …), `my uploaded`, `I wrote` | DOCUMENT | "What does my runbook say about CI?", "summarize design.pdf" |
| 3 | Short (≤ 8 words), non-question follow-up after a document-grounded assistant reply | DOCUMENT | "and the second step?" |
| 4 | Anything else | CHAT | "Explain TCP slow start" |

> **Implication:** a question about uploaded content that has no explicit signal (e.g. "What is the refund policy?") is answered from general knowledge, not retrieval. Users should reference "my notes/documents" or a filename. This is the #1 retrieval-quality item in the [roadmap](#architecture-review--improvement-roadmap).

### 4.7 Data Model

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
        string username UK "[a-z][a-z0-9_]{2,49}"
        string email UK
        string hashed_password "bcrypt"
        bool is_active
        string role "default 'user'"
        int failed_login_attempts
        timestamptz locked_until
        timestamptz last_login_at
        timestamptz created_at
        timestamptz updated_at
    }
    DOCUMENTS {
        uuid id PK
        uuid user_id FK "CASCADE"
        string filename
        enum file_type "pdf docx txt markdown html csv"
        string file_path
        int file_size_bytes
        enum processing_status "pending processing completed failed"
        int chunk_count
        text error_message
        timestamptz created_at
    }
    CONVERSATIONS {
        uuid id PK
        uuid user_id FK "CASCADE"
        string title "first 80 chars of first question"
        timestamptz created_at
        timestamptz updated_at
    }
    MESSAGES {
        uuid id PK
        uuid conversation_id FK "CASCADE"
        uuid user_id FK "CASCADE"
        enum role "user assistant system"
        text content
        json retrieval_metadata "sources: doc id, filename, page, chunk, score, snippet"
        timestamptz created_at
    }
    REFRESH_TOKENS {
        uuid id PK "= JWT jti"
        uuid user_id FK "CASCADE"
        string token_hash UK "sha256(jti)"
        timestamptz expires_at
        timestamptz revoked_at
        uuid replaced_by_token_id FK
    }
```

**Indexes**: `documents(user_id, created_at)`, `messages(user_id, conversation_id)`, `messages(conversation_id, user_id, created_at)`, `refresh_tokens(user_id, revoked_at, expires_at)`, plus unique indexes on username, email, and token_hash.

**Qdrant point** (`documents_kb`, cosine, 768-d):

```json
{
  "id": "<uuid4>",
  "vector": [768 floats],
  "payload": {
    "user_id": "…", "document_id": "…", "filename": "notes.pdf",
    "page_number": 3, "chunk_index": 12, "content": "…", "timestamp": "2026-…Z"
  }
}
```

Keyword payload indexes: `user_id`, `document_id`, `filename`. Integer indexes: `page_number`, `chunk_index`. All are provisioned idempotently at startup and on first ingestion.

### 4.8 Multi-Tenant Isolation

Isolation is enforced independently at every layer, so a bug in one layer doesn't leak data:

| Layer | Mechanism |
|---|---|
| Identity | `user_id` comes **only** from the verified JWT `sub` (`api/deps.py::get_current_user`). It is never read from body, path, or query. |
| Repositories | `DocumentRepository.get_by_id` and `ConversationRepository.get_by_id` raise `NotImplementedError`; the only fetch path is `get_by_id_for_user`. Messages filter on both `conversation_id` and `user_id`. |
| Vectors | Every point carries `user_id`. `search`, `delete_by_document`, and `count_by_document` always add a `user_id` `must` filter. No method searches or deletes by `document_id` alone. |
| Files | Physical separation: `UPLOAD_DIR/{user_id}/{document_id}/`; sanitized filenames block path traversal. |
| Caches | RAG answer cache key = `sha256(user_id | question)`. The embedding cache is content-addressed and carries no tenant data beyond the text→vector mapping. |
| Errors | Accessing another user's resource returns **404**, not 403, so resource existence isn't revealed. |
| Tests | `tests/test_cross_user_isolation.py` plus the IDOR checks in `tests/e2e_test.py`. |

### 4.9 Security Model

```mermaid
sequenceDiagram
    participant C as Client
    participant A as AuthService
    participant DB as Postgres
    C->>A: POST /auth/login {email, password}
    alt unknown email
        A->>A: dummy bcrypt check (timing parity)
        A-->>C: 401 Invalid credentials
    else locked or wrong password
        A->>DB: failed_login_attempts++ (lock 15 min after 5)
        A-->>C: 401 Invalid credentials (same message)
    else ok
        A->>DB: reset counters, last_login_at, INSERT refresh_tokens(sha256(jti))
        A-->>C: access (15 min) + refresh (7 d)
    end
    C->>A: POST /auth/refresh {refresh_token}
    A->>DB: find active token by sha256(jti)
    A->>DB: INSERT new token, revoke old (replaced_by_token_id)
    A-->>C: new access + new refresh (rotation)
    C->>A: POST /auth/logout (bearer)
    A->>DB: revoke all active refresh tokens for user
```

| Concern | Control |
|---|---|
| Passwords | bcrypt; ≥ 12 chars; must not contain username or email local part; enforces bcrypt's 72-byte limit explicitly |
| Tokens | HS256 JWT with a `type` claim (access vs. refresh can't be swapped); `exp`/`iat`/`sub` required; in production the secret must be ≥ 32 chars and not a known default; refresh tokens stored only as sha256 of `jti` |
| Brute force | Per-account lockout plus a per-IP 10/min limit on `/auth/*` |
| Uploads | Extension allow-list → MIME allow-list → content sniff on the first 1 KB (PDF/DOCX signature required; HTML/text rejected if binary signature or NUL bytes); streamed with a hard size cap; sanitized filename; rejected uploads leave no files behind |
| Prompt injection | 9 high-severity + 2 low-severity regexes on questions (HIGH → 400; empty-after-cleaning → 400). Retrieved chunks are scanned and logged. Strict system prompt plus tag delimiters that untrusted text cannot forge or close. LLM failures return a generic 502 with no internals. |
| XSS | Assistant markdown rendered with `rehype-sanitize` |
| Session end | Frontend sign-out calls `POST /auth/logout` (revokes all refresh tokens) before clearing local state |
| HTTP | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`; CORS restricted to `CORS_ORIGINS` |
| Containers | Non-root `appuser` (uid 1000), multi-stage build, no build toolchain at runtime |
| Config | `APP_ENV=production` requires `GROQ_API_KEY` and a strong, non-default `JWT_SECRET_KEY` |

### 4.10 Caching & Resilience

| Mechanism | Scope | Behavior |
|---|---|---|
| Embedding model | Process singleton (`lru_cache`) | Loaded lazily or at startup (`STARTUP_WARMUP`) |
| Cross-encoder | Process cache keyed by model name | Loaded once per process (lock-guarded) |
| Embedding L1 | Process-wide in-memory LRU (`EMBEDDING_CACHE_SIZE=4096`) | Thread-safe; shared across requests; injected test models get private caches |
| Embedding L2 | Redis, 24 h TTL (`EMBEDDING_REDIS_CACHE_ENABLED`) | Shared across workers and instances |
| RAG answer cache | Redis, 5 min TTL (`RAG_CACHE_ENABLED`, off by default) | Key = sha256(user, question); exchange still persisted |
| Redis circuit breaker | `CacheClient` | After a failure the cache is skipped for a cooldown; cache ops never raise |
| Rate-limit fallback | `RedisRateLimitStore` → `MemoryRateLimitStore` | Keeps limiting (per process) when Redis is down |
| Retries | `utils/retry.py` (sync + async) | Exponential backoff + jitter (`RETRY_*`); Qdrant transport/5xx and Groq 429/5xx/timeouts; 4xx never retried; Groq SDK retries disabled |
| Startup | Lifespan | Qdrant provisioning bounded by a 5 s timeout and non-fatal; app boots even if Qdrant is down |
| Shutdown | Lifespan | Drain worker pool (30 s), close Redis, dispose DB engine, close Qdrant client |

### 4.11 Background Processing

`TASK_WORKER` selects how `process_document_task(document_id)` runs. It always opens its own DB session.

| Mode | Mechanism | Durability | Use when |
|---|---|---|---|
| `background` (default) | FastAPI `BackgroundTasks`, after response, same process | Lost on crash/restart | Dev, tests |
| `pool` | Fixed daemon threads (`WORKER_CONCURRENCY=2`) + bounded queue (`WORKER_QUEUE_MAXSIZE=1000`, drops when full) | Lost on restart | Single-node deployments |
| `rq` (Compose default) | Redis Queue on a dedicated binary-safe connection; job id `ingest-{document_id}` (dedup), `Retry(3, [10, 60, 300] s)`, timeout 300 s; separate `rq-worker` sharing the upload volume | Survives API restarts | Production / multi-replica |

### 4.12 Observability

- **Metrics** (`/metrics`, Prometheus):
  - HTTP: requests total, latency, in-flight, rejections
  - DB: query latency, slow-query counter (> 200 ms is also logged)
  - Qdrant: operation count and latency, points upserted
  - Embeddings: requests, encode latency, cache hits/misses by tier
  - Redis: operation latency, errors, cache hits/misses
  - LLM: request count and latency
  - Retries: outbound retry count
  - Ingestion: documents by status, per-step and total pipeline time
  - Workers: queue depth, tasks processed
- **Logs**: JSON lines (`LOG_FORMAT=json`) or text, with `request_id` on every line and per-request access logs (method, path, status, duration).
- **Health**: `/health` and `/health/live` (process up); `/health/ready` checks DB and Qdrant (required) plus Redis (optional), reports latencies, and returns `503` when not ready.

### 4.13 Deployment Topology

```mermaid
flowchart LR
    U(["User"]) -->|":3000"| FE["frontend<br/>node:20-alpine<br/>Next.js standalone"]
    U -->|":8000 REST/SSE<br/>(NEXT_PUBLIC_API_URL baked at build)"| APP["app<br/>python:3.11-slim, non-root<br/>uvicorn --workers 2<br/>TASK_WORKER=rq"]
    APP --> PG[("postgres:15-alpine<br/>pg_data")]
    APP --> QD[("qdrant:v1.11.3<br/>qdrant_data")]
    APP --> RD[("redis:7-alpine<br/>redis_data")]
    APP --> UP[("upload_data volume")]
    APP -- "enqueue ingest-{id}" --> RD
    RQ["rq-worker<br/>same image, TASK_WORKER=rq"] -- BLPOP --> RD
    RQ --> PG & QD & UP
    APP -->|HTTPS| GROQ["Groq API"]
```

`app` and `rq-worker` share one YAML anchor (build, env, `UPLOAD_DIR=/app/storage/uploads`, depends_on). Postgres credentials come from `../.env` via `--env-file`. All services except `rq-worker` have health checks. `app` waits for healthy postgres, qdrant, and redis; `rq-worker` and `frontend` wait for a healthy `app`. The browser calls the API directly (CORS), so `NEXT_PUBLIC_API_URL` must be reachable from the user's machine.

### 4.14 Scaling & Bottlenecks

| Component | Scales by | Constraints |
|---|---|---|
| API | Horizontal (stateless JWT) | Each uvicorn worker loads its own BGE model (~0.5–1 GB RSS); uploads live on local disk, so replicas need a shared volume or object storage |
| Ingestion | `pool` threads or more `rq-worker` replicas | CPU-bound embedding; use `EMBEDDING_DEVICE=cuda` or a GPU worker pool for heavy loads |
| Qdrant | Vertical, then sharding/replication | Single collection with tenant filter; payload indexes keep filtered search fast. Tenant-optimized indexing or sharding is the next step at large tenant counts |
| Postgres | Pool (`DB_POOL_SIZE=10`, overflow 20) per process | Every chat turn does 2 inserts and a history read; composite indexes cover the hot paths |
| Groq | External rate limits | Retries with backoff; the streaming path does not retry |
| Redis | Single node | Optional; everything degrades gracefully without it |

Latency budget for a DOCUMENT question: embed query (~10–50 ms CPU) + Qdrant filtered search (~5–20 ms) + optional rerank (~50–200 ms) + Groq time-to-first-token. Benchmarks live in `benchmarks/`.

### 4.15 Failure Modes

| Failure | Effect | Handling |
|---|---|---|
| Qdrant down at boot | App still starts | Warning logged; readiness `503`; ingestion marks documents `failed` with the error |
| Qdrant down at query | Chat returns 5xx | Retries with backoff first |
| Redis down | No caches; per-process rate limits | Circuit breaker plus in-memory fallback; readiness reports Redis as degraded only |
| Groq error or timeout | `502` (non-stream) or `error` SSE event | Retries on transient errors (non-stream) |
| Bad or corrupt upload | `415` / `413` / `400` at upload, or `failed` with `error_message` | User sees the reason via the status endpoint |
| Worker queue full (`pool`) | Task dropped, document stays `pending` | Logged at ERROR |
| Process crash mid-ingestion (`background`/`pool`) | Document stuck in `processing` | Use `rq` (Compose default) |
| RQ worker crash mid-job | Job retried (up to 3×) | Re-ingest may duplicate vectors until point IDs are deterministic (roadmap) |

---

## Frontend

`frontend/` is a client-rendered Next.js 16 App Router app branded **Memora**.

| Route | Purpose |
|---|---|
| `/` | Landing page |
| `/login`, `/signup` | Auth forms (react-hook-form + zod) |
| `/dashboard` | Three-pane app: conversations sidebar · chat area · document sidebar with upload dialog |
| `/settings` | Profile and theme (light/dark via `next-themes`) |

- **State**: Zustand stores. `auth-store` (tokens + user, persisted to `localStorage` as `memora-auth-storage`), `chat-store` (conversations and messages; the backend is the source of truth), `documents-store` (list, uploads with progress, status polling that stops after 3 consecutive failures).
- **API client** (`lib/api.ts`): axios with a bearer interceptor; on 401 it refreshes once and retries, else logs out.
- **Streaming** (`lib/chat-stream.ts`): `fetch` + `ReadableStream` SSE parser with abort support and refresh-and-retry on 401.
- **Rendering**: `react-markdown` + `remark-gfm` + `rehype-sanitize`; source cards show filename, page, and chunk for each citation.
- **Auth guard**: client-side redirect (`components/auth-guard.tsx`).
- **Sign-out**: `signOutEverywhere()` (`lib/api.ts`) revokes server-side refresh tokens (3 s timeout, one refresh-and-retry), then clears auth, chat, and document stores.

> Next.js 16 has breaking changes from earlier versions. Read `frontend/AGENTS.md` before modifying frontend code.

---

## API Reference

All routes are under `/api/v1` unless noted. Interactive docs: `/docs` (Swagger) and `/redoc`.

### Auth — rate limit 10/min

| Method | Path | Auth | Body → Response |
|---|---|---|---|
| POST | `/auth/register` | — | `{username, email, password}` → `201 UserResponse` |
| POST | `/auth/login` | — | `{email, password}` → `{access_token, refresh_token, token_type}` |
| POST | `/auth/refresh` | — | `{refresh_token}` → new token pair (old one revoked) |
| POST | `/auth/logout` | Bearer | → `204`, revokes all refresh tokens |

### Users

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/users/profile` | Bearer | Current user |

### Documents

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/documents/upload` | Bearer | Multipart `file` → `202` + document (`pending`) |
| GET | `/documents?limit&offset` | Bearer | Paginated list (newest first) |
| GET | `/documents/{id}` | Bearer | Metadata |
| GET | `/documents/{id}/status` | Bearer | `processing_status`, `chunk_count`, `error_message` |
| DELETE | `/documents/{id}` | Bearer | `204`; removes vectors, files, and row |

### Chat & Conversations

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/chat` | Bearer | `{message, conversation_id?}` → `{answer, sources[], conversation_id}` |
| POST | `/chat/stream` | Bearer | Same request; SSE `token`/`sources`/`error` events |
| GET | `/conversations?limit&offset` | Bearer | Paginated list (newest first) |
| GET | `/conversations/{id}` | Bearer | Conversation + messages (with `retrieval_metadata`) |
| GET | `/conversations/{id}/messages` | Bearer | Paginated messages |
| DELETE | `/conversations/{id}` | Bearer | `204`; cascades messages |

### Config & Infrastructure

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/v1/config/upload` | — | `{max_upload_size_mb, allowed_extensions}` |
| GET | `/health`, `/health/live` | — | Liveness |
| GET | `/health/ready` | — | Readiness (DB, Qdrant, Redis + latency); `503` when not ready |
| GET | `/metrics` | — | Prometheus exposition |

### Error mapping

| Domain exception | HTTP |
|---|---|
| `UserAlreadyExistsException` | 409 |
| `InvalidCredentialsException`, `InvalidTokenException`, `TokenExpiredException` | 401 (`WWW-Authenticate: Bearer` for token errors) |
| `InactiveUserException` | 403 |
| `UserNotFoundException`, `DocumentNotFoundException`, `ConversationNotFoundException` | 404 |
| `PromptInjectionException`, `EmptyFileException` | 400 |
| `FileTooLargeException` | 413 |
| `UnsupportedFileTypeException` | 415 |
| Rate limit exceeded | 429 + `Retry-After` |
| `LLMException` | 502 (generic message) |
| Other `AppException` | 400 (generic message) |

---

## Configuration

All settings live in `src/core/config.py` (pydantic-settings, reads `.env`, case-sensitive). `.env.example` lists the essentials.

| Group | Variables (defaults) |
|---|---|
| App | `APP_NAME`, `APP_ENV` (`development`), `DEBUG`, `API_V1_PREFIX` (`/api/v1`), `LOG_LEVEL` (`INFO`), `LOG_FORMAT` (`json`) |
| Postgres | `POSTGRES_USER/PASSWORD/HOST/PORT/DB`, `DATABASE_URL` (overrides), `DB_POOL_SIZE` (10), `DB_MAX_OVERFLOW` (20), `DB_POOL_TIMEOUT_SECONDS`, `DB_POOL_RECYCLE_SECONDS`, `DB_ECHO`, `DB_SLOW_QUERY_THRESHOLD_MS` (200) |
| Auth | `JWT_SECRET_KEY` (**required**; ≥ 32 chars in production), `JWT_ALGORITHM` (HS256), `ACCESS_TOKEN_EXPIRE_MINUTES` (15), `REFRESH_TOKEN_EXPIRE_DAYS` (7), `MAX_FAILED_LOGIN_ATTEMPTS` (5), `ACCOUNT_LOCK_MINUTES` (15) |
| HTTP | `CORS_ORIGINS` (`["http://localhost:3000"]`), `PROPAGATE_REQUEST_ID`, `REQUEST_ID_HEADER` |
| Rate limiting | `RATE_LIMIT_ENABLED` (true), `RATE_LIMIT_DEFAULT_LIMIT/WINDOW_SECONDS` (120/60), `RATE_LIMIT_LOGIN_LIMIT/WINDOW_SECONDS` (10/60), `RATE_LIMIT_TRUSTED_HEADERS` (`[]`) |
| Redis | `REDIS_ENABLED` (false), `REDIS_URL`, `REDIS_CACHE_PREFIX`, `REDIS_SOCKET_TIMEOUT_SECONDS`, `REDIS_CONNECTION_POOL_SIZE`, `REDIS_DEFAULT_TTL_SECONDS`, `CACHE_ENABLED`, `CACHE_TTL_SECONDS` |
| Retry | `RETRY_MAX_ATTEMPTS` (3), `RETRY_BACKOFF_BASE_SECONDS` (0.2), `RETRY_MAX_DELAY_SECONDS` (5), `RETRY_JITTER` |
| Storage | `UPLOAD_DIR` (`uploads`), `MAX_UPLOAD_SIZE_MB` (25) |
| Qdrant | `QDRANT_HOST/PORT/GRPC_PORT`, `QDRANT_USE_HTTPS`, `QDRANT_API_KEY`, `QDRANT_COLLECTION_NAME` (`documents_kb`), `QDRANT_UPSERT_BATCH_SIZE` (256), `QDRANT_TIMEOUT_SECONDS`, `QDRANT_GRPC_ENABLED`, `STARTUP_QDRANT_TIMEOUT_SECONDS` (5) |
| Embeddings | `EMBEDDING_MODEL_NAME` (`BAAI/bge-base-en-v1.5`), `EMBEDDING_DIMENSION` (768), `EMBEDDING_BATCH_SIZE` (32), `EMBEDDING_CACHE_SIZE` (4096), `EMBEDDING_DEVICE`, `EMBEDDING_REDIS_CACHE_ENABLED`, `EMBEDDING_REDIS_CACHE_TTL_SECONDS` (86400) |
| Chunking | `CHUNK_SIZE` (800), `CHUNK_OVERLAP` (120) |
| LLM | `GROQ_API_KEY` (required in production), `GROQ_MODEL` (`openai/gpt-oss-120b`), `GROQ_MAX_TOKENS` (1024), `GROQ_TEMPERATURE` (0.2), `GROQ_TIMEOUT_SECONDS` (60) |
| Retrieval | `RETRIEVAL_TOP_K` (8), `RETRIEVAL_SCORE_THRESHOLD` (0.46, tuned for BGE), `RERANK_ENABLED` (false), `RERANK_MODEL_NAME`, `RERANK_TOP_K` (4) |
| Context / history | `CONTEXT_MAX_CHARACTERS` (6000), `CONTEXT_DEDUPE_THRESHOLD` (0.95), `CONVERSATION_HISTORY_LIMIT` (8), `CONVERSATION_HISTORY_MAX_CHARACTERS` (4000), `MAX_QUESTION_LENGTH` (2000) |
| Answer cache | `RAG_CACHE_ENABLED` (false), `RAG_CACHE_TTL_SECONDS` (300) |
| Workers | `TASK_WORKER` (`background`/`pool`/`rq`), `WORKER_CONCURRENCY` (2), `WORKER_QUEUE_MAXSIZE` (1000), `WORKER_SHUTDOWN_TIMEOUT_SECONDS` (30), `RQ_QUEUE_NAME`, `RQ_DEFAULT_TIMEOUT` (300), `RQ_MAX_RETRIES` (3), `RQ_RESULT_TTL` |
| Observability | `METRICS_ENABLED` (true), `METRICS_PATH` (`/metrics`), `STARTUP_WARMUP` (false) |
| Frontend | `NEXT_PUBLIC_API_URL` (build-time; default `http://localhost:8000/api/v1`) |

---

## Testing

| Suite | Command | Needs |
|---|---|---|
| Unit + integration (594 tests, 29 files) | `pytest -q` | Nothing: SQLite in-memory, fake embedding model, mocked or in-process Qdrant, rate limiting off |
| Live integration | `pytest --run-live tests/test_live_integration.py` | Qdrant + model weights |
| Benchmarks | `pytest benchmarks/ --benchmark-only [--run-live]` | Optional live mode |
| E2E smoke (32 checks: auth, upload, RAG, persistence, IDOR, SSE, errors) | `python tests/e2e_test.py` | Running stack (+ `GROQ_API_KEY` for LLM checks) |
| Hybrid routing E2E | `python tests/e2e_hybrid_rag.py` | Running stack |
| Frontend | `cd frontend && npm run lint && npm run build` | Node 20 |

Coverage spans auth flows, cross-user isolation, document upload and validation, all loaders, cleaner, splitter, compressor, prompt builder, injection guard, intent classifier, query router, RAG service (fake LLM + lexical embeddings), chat API and SSE, LLM service, vector repository, embedding cache, rate limiter, Redis circuit breaker, retry, health, worker pool, RQ dispatch, and reranker.

On Windows, set `$env:PYTHONIOENCODING = "utf-8"` before running the E2E scripts.

---

## Project Structure

```
.
├── src/
│   ├── main.py                    # App factory, middleware, exception mapping, lifespan, health/metrics
│   ├── api/
│   │   ├── deps.py                # DI wiring; get_current_user; dispatcher selection
│   │   └── v1/{router.py, endpoints/, schemas/}
│   ├── core/                      # config, security, rate_limiter, redis_client, metrics, logging, health, context, exceptions, constants
│   ├── db/                        # engine, SessionLocal, get_db, slow-query hooks; base_class imports all models
│   ├── models/                    # User, Document, Conversation, Message, RefreshToken
│   ├── repositories/              # Ownership-scoped SQL repos + VectorRepository (Qdrant)
│   ├── services/                  # auth, document, ingestion, embedding, llm, conversation, rag
│   ├── rag/
│   │   ├── chains/                # injection_guard, intent_classifier, query_router, prompt_builder
│   │   ├── loaders/               # pdf, docx, txt, markdown, html, csv + factory
│   │   ├── cleaners/ splitters/ context/ rerankers/
│   ├── vectorstore/               # Qdrant client singleton, collection + payload index provisioning
│   ├── workers/                   # pool.py (threads), rq_worker.py (RQ)
│   └── utils/                     # retry, file_utils, timing
├── alembic/versions/              # 0001–0007
├── frontend/
│   └── src/{app, components, lib, stores, types}
├── docker/                        # Dockerfile, Dockerfile.frontend, docker-compose.yml, entrypoint.sh
├── tests/                         # pytest suite + e2e scripts + sample PDFs
├── benchmarks/                    # pytest-benchmark suites
├── requirements.txt / requirements-dev.txt
├── PROJECT_RULES.md               # Architecture rules
└── CLAUDE.md                      # AI-agent guide
```

---

## Migration History

| # | Description |
|---|---|
| 0001 | `users` (UUID PK, username, email, hashed_password, is_active, timestamps); enables `pgcrypto` |
| 0002 | `documents` (user_id FK CASCADE, file metadata, status, chunk_count) |
| 0003 | Composite index `(user_id, created_at)` on documents |
| 0004 | Auth hardening: `role`, `failed_login_attempts`, `locked_until`, `last_login_at`; `refresh_tokens` table |
| 0005 | `conversations` + `messages` |
| 0006 | `messages.retrieval_metadata` JSON |
| 0007 | Composite index `(conversation_id, user_id, created_at)` on messages |

---

## Architecture Review & Improvement Roadmap

### Resolved in the 2026-12-16 hardening pass

| Area | Was | Now |
|---|---|---|
| Ingestion | Zero-chunk docs stuck in `processing`; Qdrant-down docs stuck in `pending` | Both are terminal error boundaries → `failed` + `error_message` |
| Routing | History-aware follow-up rule never fired | `HistoryItem` carries `retrieval_metadata`; follow-ups after grounded answers retrieve |
| Streaming | Sync pipeline iterated on the event loop | Driven per-event via `anyio.to_thread`; shielded cleanup |
| Reranking | Cross-encoder reloaded per request; order then undone by compressor sort | Process-wide model cache; results carry CE relevance as `score` |
| Embeddings | L1 cache and encode lock per request | Process-wide L1 cache + encode lock |
| Prompt safety | Chunk text could close `</context>`; control-char question → 500 | `neutralize_delimiters` on all untrusted text; `InvalidQuestionException` → 400 |
| Uploads | Garbage bytes accepted as PDF/DOCX; whole file read to sniff 8 bytes; orphans on rejection | Strict signatures, NUL sniffing, 1 KB read, directory cleanup |
| Workers | RQ on the `decode_responses`/1 s-timeout client (broken); fixed worker name; retries unused | Dedicated RQ connection, `ingest-{id}` job ids, `Retry`, unique worker names; Compose uses `rq` |
| Infra | rq-worker idle without uploads volume; hard-coded Postgres creds; partial `pyproject.toml` | Shared app anchor + volume; creds from `.env`; full `pyproject` + `uv.lock` |
| Auth (UI) | Logout never revoked refresh tokens | Sign-out calls `/auth/logout` first |

### Target architecture (proposed)

```mermaid
flowchart LR
    B["Browser<br/>access token in memory<br/>refresh = HttpOnly cookie · CSP"] --> GW["TLS reverse proxy<br/>trusted X-Forwarded-For"]
    GW --> API["FastAPI (no torch)<br/>per-user limits · request deadline<br/>OTel tracing"]
    API --> EMB["Model server (TEI / Infinity)<br/>BGE embed + cross-encoder"]
    API --> QD[("Qdrant<br/>is_tenant user_id index · int8 quant<br/>dense + BM25 sparse (RRF)")]
    API --> PG[("Postgres + RLS<br/>outbox · soft delete · token families")]
    API --> RD[("Redis<br/>atomic limits · kb_version cache keys")]
    API --> LLM["LLM gateway<br/>Groq · query rewrite · cited answers"]
    API --> OBJ[("Object storage<br/>users/{uid}/docs/{id}")]
    PG -- outbox --> W["RQ workers (N)<br/>idempotent: uuid5 point ids<br/>content_sha256 dedup"]
    W --> EMB & QD & OBJ
    W --> REC["Nightly reconciler<br/>Postgres ↔ Qdrant ↔ storage"]
    EVAL["Eval harness in CI<br/>recall@k · MRR · faithfulness"] -.-> API
```

### Prioritized roadmap

Evidence for each item was checked against the code; file references point at the current tree.

| # | Item | Why (evidence) | Impact | Effort | Phase |
|---|---|---|---|---|---|
| 1 | **Retrieve-always routing** — embed + search every non-small-talk message; route to DOCUMENT when any hit clears the threshold | `query_router.py` defaults to CHAT, so "What's the deadline for project X?" never searches | H | S | now |
| 2 | **Idempotent ingestion** — `uuid5(document_id, chunk_index)` point ids, delete-before-upsert, `documents.content_sha256` unique per user | `vector_repository.upsert_chunks` uses random `uuid4`; RQ retries now exist and can duplicate | H | S | now |
| 3 | **CI pipeline** — ruff, pyright, pytest against Postgres/Qdrant/Redis service containers, alembic up/down, frontend lint/tsc/build, pip-audit | No `.github/`; tests only on SQLite | H | S | now |
| 4 | **Refresh-token families + single-flight refresh** — reuse of a revoked token revokes the family; `SELECT … FOR UPDATE`; one shared refresh promise in the client | `auth_service.refresh_access_token`; duplicate refresh logic in `lib/api.ts` and `lib/chat-stream.ts` | H | S | now |
| 5 | **Rerank pipeline tuning** — fetch 30–50 candidates without the cosine threshold, rerank, threshold on CE relevance | Threshold applied pre-rerank; only `2*top_k` candidates (`rag_service.answer`) | H | S | now |
| 6 | **Consistent deletes** — soft-delete (`deleting`), ingestion re-checks status before upsert/finalize, cleanup job, nightly reconciler | `document_service.delete_document` deletes Qdrant → disk → Postgres non-atomically | H | M | next |
| 7 | **Token storage** — refresh token in `HttpOnly; Secure; SameSite=Strict` cookie scoped to `/auth/refresh`, access token in memory, strict CSP | `auth-store.ts` persists both tokens to `localStorage` | H | M | next |
| 8 | **Retrieval quality** — eval harness first, then history-aware query rewriting, hybrid BM25 + dense (Qdrant RRF), heading/filename-prefixed chunk embeddings, numbered citations returning only cited sources | Raw follow-ups embedded as-is; dense-only search; all compressed chunks returned as sources | H | M | next |
| 9 | **Rate limiting** — atomic `INCR`+`EXPIRE` (pipeline/Lua), `redis.asyncio`, per-user limits on `/chat` and `/documents`, proxy-aware client IP, separate refresh bucket | `rate_limiter.py`, `main.py::_client_identity` | M | S | next |
| 10 | **Model server** — move embedding + reranking to TEI/Infinity; API image drops torch | Each uvicorn worker loads its own BGE (~0.5–1 GB) | H | M | later |
| 11 | **Qdrant multitenancy** — `is_tenant=True` keyword index, int8 scalar quantization, startup dimension check, collection aliases for zero-downtime reindex | `collection_manager.py` plain keyword index, no dimension validation | M | S | later |
| 12 | **Object storage + RLS** — S3/MinIO uploads; Postgres RLS with `SET LOCAL app.user_id` and a non-owner app role | Local volume couples API and workers; isolation is application-only | M | M | later |
| 13 | **Cache & data hygiene** — `kb_version` in answer-cache keys; JSONB `retrieval_metadata` with references only; retention + account erasure; order conversations by `updated_at` | Cache not invalidated on upload/delete; snippets duplicated per message | M | M | later |
| 14 | **Observability** — OpenTelemetry spans (guard → embed → search → rerank → LLM → persist) propagated into RQ jobs; RAG metrics (top-1 score, refusal rate, route split, tokens/cost) | Metrics exist, no tracing or quality signals | M | M | later |
| 15 | **Data egress & infra auth** — document what goes to Groq, optional local LLM; require Redis password and Qdrant API key; stop publishing DB ports | `.env.example`, `docker-compose.yml` | M | S | later |
