# CLAUDE.md

Guidance for AI agents working in this repository. Read `README.md` → "System Design" for diagrams; this file is the operational cheat-sheet.

## What this is

**Memora** (backend codename *Second Brain*): a multi-tenant RAG app. Uploads are extracted, chunked, embedded (BGE dense 768-d + in-house BM25 sparse) and stored in Qdrant → every non-small-talk chat message runs hybrid retrieval over the user's own vectors → grounded answers from a Groq LLM with numbered `[n]` citations.

- Backend: `src/` — FastAPI (sync SQLAlchemy 2.0 + psycopg2), Pydantic v2, Qdrant 1.11, sentence-transformers, Groq, Redis/RQ, PyJWT, Prometheus.
- Frontend: `frontend/` — Next.js 16 App Router, React 19, Zustand, axios, Tailwind 4. **Read `frontend/AGENTS.md`**: this Next.js version has breaking changes; consult `frontend/node_modules/next/dist/docs/` before Next-specific code.
- Infra: `docker/` (postgres, qdrant, redis, app, rq-worker, frontend) · CI: `.github/workflows/ci.yml` · Evals: `evals/`.

## Commands

```bash
# Backend deps — pyproject.toml/uv.lock mirror requirements*.txt (keep pins identical; Dockerfile uses requirements.txt)
uv sync                                             # Linux pulls CUDA torch; for CPU-only install torch from the cpu index first

# Infra only (do NOT `up` the whole file for local dev). .env needs POSTGRES_PASSWORD, REDIS_PASSWORD (hex), QDRANT_API_KEY
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres qdrant redis
# host-run app then needs REDIS_URL=redis://:<REDIS_PASSWORD>@localhost:6379/0 and AUTH_COOKIE_SECURE=false
alembic upgrade head
uvicorn src.main:app --reload                       # http://localhost:8000/docs

# Tests (SQLite in-memory + fake model/Qdrant; no Docker needed)
pytest -q
TEST_DATABASE_URL=postgresql+psycopg2://u:p@localhost:5432/test pytest -q   # same suite on Postgres (FKs enforced)
pytest --run-live tests/test_live_integration.py    # real Qdrant + model weights
python -m evals.run_retrieval_eval --k 5 --hybrid [--rerank] [--fail-under 0.9]   # retrieval quality (real model)
python tests/e2e_test.py / python tests/e2e_hybrid_rag.py                          # against a running stack
ruff check src tests alembic benchmarks evals

# Migrations — sequential ids (latest: 0009)
alembic revision --rev-id 0010 -m "description"    # revision="0010", down_revision="0009"
alembic upgrade head / alembic downgrade -1         # CI runs upgrade → downgrade base → upgrade on Postgres

# Reindex Qdrant (model change / enable hybrid on a legacy collection)
python -m src.vectorstore.reindex --version v2 [--swap]

# Frontend (npm — package-lock.json is committed)
cd frontend && npm ci && npm run dev                # http://localhost:3000
npm run lint && npx tsc --noEmit && npm run build

# Full stack (--env-file is REQUIRED: credentials are interpolated from the root .env)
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
src/main.py          app factory, middleware (async rate limiter), exception→HTTP mapping, lifespan, /health, /metrics
src/api/deps.py      DI wiring; get_current_user is the ONLY place identity is derived
src/api/v1/          endpoints/{auth,users,documents,chat,config}.py + schemas/
src/services/        auth (token families), document (dedup, 2-phase delete), ingestion, embedding, llm, conversation, rag (orchestrator)
src/repositories/    SQLAlchemy repos (ownership-scoped) + vector_repository (sole Qdrant access, hybrid search)
src/rag/chains/      injection_guard, intent_classifier, query_router, query_rewriter, prompt_builder, citations
src/rag/             sparse/ (BM25 encoder), loaders/, cleaners/, splitters/, context/compressor, rerankers/
src/core/            config, security (bcrypt + PyJWT), rate_limiter (redis.asyncio), redis_client, metrics, logging, health
src/workers/         pool.py, rq_worker.py (dedicated RQ connection)
src/vectorstore/     client singleton, collection/alias management (collection_manager), reindex CLI
alembic/versions/    0001..0009 hand-written migrations
evals/               corpus, datasets, metrics, run_retrieval_eval.py (README has baselines)
```

Layering: **endpoint (thin) → service (logic, raises domain exceptions) → repository (DB/Qdrant)**. Services never import FastAPI/HTTP; `main.py::_register_exception_handlers` maps `src/core/exceptions.py` → status codes.

## Non-negotiable invariants

1. **Tenant isolation.** Every Postgres query on user-owned data filters by `user_id`; every Qdrant search/delete/count (both hybrid prefetch legs *and* the dense score lookup) filters on payload `user_id`. `DocumentRepository.get_by_id` / `ConversationRepository.get_by_id` raise `NotImplementedError` — use `get_by_id_for_user`. `MessageRepository` filters on `conversation_id` and `user_id`. Per-user dedup only. `tests/test_cross_user_isolation.py` must stay green.
2. **Identity only from the JWT** (`deps.get_current_user` → `payload["sub"]`). Never accept `user_id` from body/path/query.
3. **Domain exceptions, not `HTTPException`**, in services/repos. New exception ⇒ add a handler in `main.py` (before the generic `AppException` handler).
4. **Config only via `src/core/config.py::settings`.** New setting ⇒ `Settings` (+ validator if ranged), `.env.example`, README config table.
5. **Uploads are untrusted.** Extension → MIME → content sniff (`utils/file_utils.validate_magic_bytes`: PDF/DOCX signature required, NUL bytes rejected in text) → per-user SHA-256 dedup. Any rejection must delete the saved directory.
6. **Prompt safety.** Questions pass `PromptInjectionGuard.validate_question` first. All untrusted text in prompts (chunks, filenames, history, question) goes through `prompt_builder.neutralize_delimiters`. Refusal text is the `INSUFFICIENT_CONTEXT_RESPONSE` constant (tests assert on it). Rewriter output is re-scanned by the guard.
7. **Grounding gate.** Explicit document questions (router `explicit_document_reference`) with no relevant chunks get the deterministic refusal — never an LLM call with empty context. General questions with no relevant chunks go to the conversational path with no sources.
8. **Score semantics.** `SearchResult.score` = dense cosine (drives thresholds/grounding); `rank_score` = RRF fusion order (compressor sorts by it when set). Rerankers replace `score` with their own relevance (CE sigmoid) and RAGService clears `rank_score` after reranking. Don't feed RRF scores into thresholds.
9. **Thresholds are model-specific**: `RETRIEVAL_SCORE_THRESHOLD=0.46`, `HYBRID_SPARSE_ONLY_MIN_DENSE_SCORE=0.40`, `RERANK_SCORE_THRESHOLD=0.3` were tuned with `evals/` for `bge-base-en-v1.5`/MiniLM CE. Change only with an eval run; changing the embedding model/dimension requires a reindex.
10. **Ingestion is idempotent and delete-safe.** Point IDs `uuid5(document_id:chunk_index)`, delete-before-upsert; status writes are conditional (`!= deleting`); ingestion re-checks status before upsert/finalize. Both `process_document` and `process_document_task` are terminal error boundaries (never leave `pending`/`processing`). Background tasks open their own `SessionLocal()`.
11. **RQ uses `workers/rq_worker.rq_connection()`**, never `core/redis_client.get_redis()` (`decode_responses=True`, 1 s timeout — breaks RQ). Jobs: `job_id=ingest-{document_id}`, `Retry`.
12. **Auth sessions.** Refresh tokens are families (`family_id`); rotation locks the row (`FOR UPDATE`); reuse outside `REFRESH_REUSE_GRACE_SECONDS` revokes the family. The browser never sees the refresh token (HttpOnly cookie, path `/api/v1/auth`); access token lives in memory; all client refreshes go through the single-flight `refreshSession()`.
13. **LLM calls.** `LLMService.complete()` retries transient errors (classified through the `LLMException.__cause__`); best-effort calls with a latency budget (query rewriting) use `complete_once()`; streaming is never retried.
14. **Heavy models are process singletons** (embedding model + shared L1 cache/encode lock; cross-encoder via `_load_cross_encoder(model_name)`). No per-request model or cache construction.

## Behaviour that surprises people

- **Routing is `retrieve_always`**: every non-small-talk message is embedded and searched; grounded only if relevant chunks survive the thresholds. `ROUTING_MODE=heuristic` restores the old regex-gated CHAT default.
- **Citations filter sources**: the API returns only sources the model cited (`citation` = original `[n]`), falling back to all compressed sources if none parse. Persisted `retrieval_metadata` holds the same subset.
- **Rate limits** are per user (valid bearer) else per IP, with separate buckets: chat 30/min, upload 20/min, login/register 10/min (IP), refresh 30/min (IP), default 120/min. Client IP behind proxies needs `RATE_LIMIT_TRUSTED_PROXY_COUNT`.
- **Uploading the same file twice → 409** (same user only). **DELETE may return 503**; the row stays `deleting` (hidden) and DELETE is retryable.
- **Hybrid needs the new collection schema** (named `dense` + `sparse` vectors). Legacy single-vector collections silently fall back to dense-only (warning logged) until reindexed.
- `/chat/stream` SSE: `token` … → `sources` (last on success, items carry `citation`) or `error`.
- Tests force `DATABASE_URL=sqlite:///:memory:` and disable rate limiting in `tests/conftest.py`; SQLite doesn't enforce FKs — create the owning `User` row in fixtures (CI runs the suite on Postgres).

## Open issues (see README → "Architecture Review & Improvement Roadmap")

Don't reintroduce anything listed under README → "Delivered". Remaining:

| Where | Problem |
|---|---|
| deployment | Each uvicorn worker loads BGE (~0.5–1 GB) — model server (TEI/Infinity) planned. |
| `src/services/document_service.py` | No sweeper for rows stuck in `deleting`; no Postgres ↔ Qdrant ↔ disk reconciler. Dedup check isn't atomic (needs a partial unique index). |
| `src/services/rag_service.py` answer cache | Key isn't invalidated on upload/delete (`kb_version` planned); off by default. |
| `frontend/next.config.ts` | CSP still allows `'unsafe-inline'` scripts (nonces planned). `SameSite=Strict` cookie requires same-site frontend/API. |
| isolation | Application-level only; Postgres RLS planned. Uploads on a local volume; object storage planned. |
| `evals/` | 40 questions — differences < 0.05 are noise; no answer-faithfulness eval yet. |
| observability | No tracing (OpenTelemetry planned). |

## Verification checklist before finishing

- `pytest -q` green; for RAG/routing/retrieval changes also run `tests/test_rag_service.py tests/test_query_router.py tests/test_vector_repository.py tests/test_chat_api.py` **and** the retrieval eval (compare with `evals/README.md`).
- Touching isolation/auth: `tests/test_cross_user_isolation.py tests/test_auth.py`.
- `ruff check src tests alembic benchmarks evals` clean.
- Frontend changes: `npm run lint && npx tsc --noEmit && npm run build` in `frontend/`.
- Schema change: new Alembic revision (next `0010`) + model update + `src/db/base_class.py` import if a new model; must survive `downgrade base`.
