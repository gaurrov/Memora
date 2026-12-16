# CLAUDE.md

Guidance for AI agents working in this repository. Read `README.md` → "System Design" for diagrams; this file is the operational cheat-sheet.

## What this is

**Memora** (backend codename *Second Brain*): a multi-tenant RAG app. Users upload documents → text is extracted, chunked, embedded (BGE, 768-d) and stored in Qdrant → chat questions are routed, retrieved against the user's own vectors, and answered by a Groq-hosted LLM with citations.

- Backend: `src/` — FastAPI 0.115 (sync SQLAlchemy 2.0 + psycopg2), Pydantic v2, Qdrant 1.11, sentence-transformers, Groq, Redis/RQ, Prometheus.
- Frontend: `frontend/` — Next.js 16 App Router, React 19, Zustand, axios, Tailwind 4, shadcn/base-ui. **Read `frontend/AGENTS.md`**: this Next.js version has breaking changes; consult `frontend/node_modules/next/dist/docs/` before writing frontend code.
- Infra: `docker/` — Compose stack (postgres, qdrant, redis, app, rq-worker, frontend).

## Commands

```bash
# Backend deps — pyproject.toml mirrors requirements*.txt (keep them in sync; Dockerfile uses requirements.txt)
uv sync                                             # Linux pulls CUDA torch; for CPU-only install torch from the cpu index first

# Infra only (do NOT `up` the whole file for local dev; it builds app + frontend too)
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant redis
alembic upgrade head
uvicorn src.main:app --reload                       # http://localhost:8000/docs

# Tests (SQLite in-memory + fake model/Qdrant; no Docker needed)
pytest -q
pytest tests/test_rag_service.py -q                 # single file
pytest -k "isolation" -q                            # by keyword
pytest --run-live tests/test_live_integration.py    # real Qdrant + model weights
pytest benchmarks/ --benchmark-only [--run-live]
python tests/e2e_test.py                            # 32-check smoke test against a running stack
python tests/e2e_hybrid_rag.py                      # CHAT vs DOCUMENT routing e2e

# Migrations
alembic revision --rev-id 0008 -m "description"    # sequential ids: revision="0008", down_revision="0007"
alembic upgrade head / alembic downgrade -1

# Frontend (npm — package-lock.json is committed)
cd frontend && npm ci && npm run dev                # http://localhost:3000
npm run lint && npm run build

# Full stack (--env-file is REQUIRED: postgres creds are interpolated from the root .env)
cp .env.example .env && cd docker && docker compose --env-file ../.env up --build -d
```

Windows: set `PYTHONIOENCODING=utf-8` before running e2e scripts.

**Windows test env on this workstation**: Application Control blocks venv `python.exe` copies and grpcio ≥ 1.86's DLL. Deps are installed into gitignored `.deps/` (grpcio pinned 1.66.2 there) and run with the uv-managed interpreter:

```bash
PY=$(uv python find 3.11); export PYTHONPATH=".deps;.deps/win32;.deps/win32/lib;.;" PATH="$PATH:$(pwd)/.deps/pywin32_system32"
"$PY" -m pytest -q -p no:cacheprovider
```

## Layout (backend)

```
src/main.py          app factory, middleware, exception→HTTP mapping, lifespan, /health, /metrics
src/api/deps.py      DI wiring; get_current_user is the ONLY place identity is derived
src/api/v1/          endpoints/{auth,users,documents,chat,config}.py + schemas/
src/services/        auth, document, ingestion, embedding, llm, conversation, rag (orchestrator)
src/repositories/    SQLAlchemy repos (ownership-scoped) + vector_repository (sole Qdrant access)
src/rag/             chains/{injection_guard,intent_classifier,query_router,prompt_builder},
                     loaders/ (pdf,docx,txt,md,html,csv), cleaners/, splitters/, context/compressor, rerankers/
src/core/            config (Settings), security (bcrypt/JWT), rate_limiter, redis_client, metrics, logging, health
src/workers/         pool.py (thread pool), rq_worker.py (RQ dispatch + worker entrypoint)
src/vectorstore/     qdrant client singleton + idempotent collection/payload-index provisioning
alembic/versions/    0001..0007 hand-written migrations
```

Layering: **endpoint (thin) → service (logic, raises domain exceptions) → repository (DB/Qdrant)**. Services never import FastAPI/HTTP; `main.py::_register_exception_handlers` maps `src/core/exceptions.py` → status codes.

## Non-negotiable invariants

1. **Tenant isolation.** Every Postgres query on user-owned data filters by `user_id`; every Qdrant search/delete/count filters on payload `user_id`. `DocumentRepository.get_by_id` / `ConversationRepository.get_by_id` raise `NotImplementedError` on purpose — use `get_by_id_for_user`. `MessageRepository` filters on both `conversation_id` and `user_id`. Never add a Qdrant method that omits the `user_id` filter. `tests/test_cross_user_isolation.py` must stay green.
2. **Identity only from the JWT** (`deps.get_current_user` → `payload["sub"]`). Never accept `user_id` from body/path/query.
3. **Domain exceptions, not `HTTPException`**, in services/repos. New exception ⇒ add a handler in `main.py`.
4. **Config only via `src/core/config.py::settings`.** No `os.environ` reads. New setting ⇒ add to `Settings`, `.env.example`, and README config table.
5. **Uploads are untrusted.** Keep the 3-layer validation (extension allow-list → MIME → magic bytes) in `utils/file_utils.py` and `core/constants.py`; storage path is `UPLOAD_DIR/{user_id}/{document_id}/{sanitized_name}`.
6. **Prompt-injection defense**: questions pass `PromptInjectionGuard.validate_question` before anything else; retrieved chunks are scanned (logged, not dropped) and wrapped in `<context>` tags; refusal text is the `INSUFFICIENT_CONTEXT_RESPONSE` constant (tests assert on it).
7. **Never call the LLM with empty context on the DOCUMENT route** — return the deterministic refusal.
8. Background tasks (`ingestion_service.process_document_task`) open their own `SessionLocal()`; never pass a request-scoped session into a worker.
9. `RETRIEVAL_SCORE_THRESHOLD=0.46` is tuned for `bge-base-en-v1.5`; retune if the embedding model changes. Changing `EMBEDDING_DIMENSION` requires recreating the Qdrant collection.
10. **Untrusted text in prompts** (chunks, filenames, history, question) goes through `prompt_builder.neutralize_delimiters`; never interpolate raw text into the `<context>/<source>/<history>/<question>` envelope.
11. **Rerankers return results carrying their own relevance as `score`** (cross-encoder: sigmoid of logit) because `ContextCompressor` re-sorts by `score`.
12. **RQ uses `workers/rq_worker.rq_connection()`**, never `core/redis_client.get_redis()` (that client is `decode_responses=True` with a 1 s read timeout — incompatible with RQ). Jobs are enqueued with `job_id=ingest-{document_id}` and `Retry`.
13. **Ingestion never leaves a row in `pending`/`processing` on error** — both `process_document` and `process_document_task` are terminal error boundaries that set `failed` + `error_message`.
14. Heavy models are process singletons: embedding model + shared L1 cache/encode lock (`embedding_service`), cross-encoder via module-level `_load_cross_encoder(model_name)`. Don't add per-instance model caches.

## Behaviour that surprises people

- **Query routing defaults to CHAT.** `rag/chains/query_router.py` sends a message to retrieval only on explicit document signals (`my notes`, `*.pdf`, `according to`, `from`, `what did I write`, `my uploaded …`). A bare "What is the refund policy?" goes to the LLM with `CONVERSATIONAL_SYSTEM_PROMPT` and **no retrieval**. `tests/test_query_router.py` and `tests/e2e_hybrid_rag.py` encode this contract.
- Every chat turn is persisted (user + assistant `Message`; assistant carries `retrieval_metadata` JSON of sources). New conversations get `title = question[:80]`.
- `/chat/stream` SSE events: `token` → … → `sources` (always last on success) or `error`. The frontend (`frontend/src/lib/chat-stream.ts`) parses these manually over `fetch` + `ReadableStream`.
- Auth endpoints share a stricter rate limit (10/min) keyed on client IP (or first `RATE_LIMIT_TRUSTED_HEADERS` value).
- Tests force `DATABASE_URL=sqlite:///:memory:` and disable rate limiting in `tests/conftest.py`; Postgres-only SQL will pass migrations but fail tests — keep ORM portable.

## Open issues (verified; full roadmap in README → "Architecture Review & Improvement Roadmap")

Fixed 2026-12-16 — don't reintroduce: zero-chunk / Qdrant-down ingestion stuck states, history-aware routing, SSE event-loop blocking, cross-encoder reload per request, per-request L1 cache, control-char question → 500, weak magic bytes + orphan upload files, RQ on the `decode_responses` client, rerank order undone by the compressor, `</context>` breakout from chunks, compose rq/volume/creds, incomplete pyproject, logout not revoking refresh tokens.

| Where | Problem |
|---|---|
| `src/rag/chains/query_router.py` | Routing defaults to CHAT; document questions without explicit signals skip retrieval (product decision; proposal: always retrieve, route on score). |
| `src/repositories/vector_repository.py` `upsert_chunks` | Random `uuid4` point IDs → an RQ retry or re-ingest duplicates vectors. Use `uuid5(document_id, chunk_index)` + delete-before-upsert. |
| `src/services/document_service.py` `delete_document` | Qdrant → disk → Postgres deletes aren't atomic; an in-flight ingestion can re-upsert vectors after delete. |
| `src/services/auth_service.py` `refresh_access_token` | No refresh-token reuse detection / family revocation, no row lock; frontend has no single-flight refresh (`lib/api.ts`, `lib/chat-stream.ts`). |
| `src/core/rate_limiter.py` | `INCR` then `EXPIRE` not atomic; sync Redis call in async middleware; identity from left-most `X-Forwarded-For`. |
| `src/services/rag_service.py` | Cosine `RETRIEVAL_SCORE_THRESHOLD` applied before reranking; only `2*top_k` candidates reranked. Answer cache not invalidated on upload/delete. |
| `frontend/src/stores/auth-store.ts` | Tokens in `localStorage`; no CSP. |
| repo | No CI, no ruff/pyright config; tests only run on SQLite. |

## Verification checklist before finishing

- `pytest -q` green (full suite, 594 tests as of 2026-12-16); for RAG/routing changes also run `tests/test_rag_service.py tests/test_query_router.py tests/test_chat_api.py`.
- Touching isolation/auth: `tests/test_cross_user_isolation.py tests/test_auth.py`.
- Frontend changes: `npm run lint && npm run build` in `frontend/`.
- Schema change: new Alembic revision + model update + `src/db/base_class.py` import if a new model.
