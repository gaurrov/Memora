"""
RAG service - orchestrates the full retrieval-augmented generation flow:

    Question
        |
        v
    [guard] validate question (prompt-injection defense)
        |
        v
    [embed] embed_query() -> query vector
        |
        v
    [search] VectorRepository.search(query, user_id, top-K, score_threshold)
        |            ^ always filtered by user_id (cross-user retrieval
        |              is structurally impossible)
        v
    [rerank] optional cross-encoder reranking (RERANK_ENABLED)
        |
        v
    [compress] ContextCompressor -> budgeted, deduped context
        |
        v
    [prompt] PromptBuilder -> (system_prompt, user_prompt)
        |
        v
    [llm] LLMService.complete() -> answer
        |
        v
    [save] Conversation + user/assistant messages persisted (user-scoped)

Routing (``ROUTING_MODE``): ``retrieve_always`` (default) searches every
non-small-talk message. If nothing relevant survives the threshold, the
message is answered as a plain CHAT reply (no sources) -- unless it carried
an explicit document reference, in which case the polite refusal is returned
WITHOUT calling the LLM. ``heuristic`` retrieves only on explicit signals.
The model is never called with empty document context on the DOCUMENT route.

`user_id` comes only from the authenticated request (via deps), never
from the client, and is threaded into every repository/vector call.
"""
import hashlib
import logging
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Iterator, Sequence

from src.core.config import settings
from src.core.constants import MessageRole
from src.core.exceptions import ConversationNotFoundException
from src.models.conversation_model import Conversation
from src.models.message_model import Message
from src.rag.chains.injection_guard import PromptInjectionGuard
from src.rag.chains.citations import select_cited_sources
from src.rag.chains.intent_classifier import is_conversational
from src.rag.chains.prompt_builder import (
    CONVERSATIONAL_SYSTEM_PROMPT,
    INSUFFICIENT_CONTEXT_RESPONSE,
    HistoryItem,
    PromptBuilder,
)
from src.rag.chains.query_rewriter import QueryRewriter
from src.rag.chains.query_router import QueryRouter, Route, RoutingResult
from src.rag.context.compressor import CompressedContext, ContextCompressor, ContextChunk
from src.rag.rerankers.base import IdentityReranker, Reranker
from src.repositories.conversation_repository import ConversationRepository
from src.repositories.message_repository import MessageRepository
from src.repositories.vector_repository import SearchResult, VectorRepository
from src.services.embedding_service import EmbeddingService
from src.services.llm_service import LLMMessage, LLMService

logger = logging.getLogger("second_brain.rag")


@dataclass(frozen=True)
class SourceRef:
    """Provenance for a retrieved chunk surfaced to the API consumer."""

    document_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    score: float
    snippet: str
    # 1-based number of the <source id> in the prompt; set when the answer cites it.
    citation: int | None = None


@dataclass(frozen=True)
class RAGResult:
    answer: str
    conversation_id: uuid.UUID
    user_message_id: uuid.UUID
    assistant_message_id: uuid.UUID
    refused: bool
    sources: list[SourceRef]


class RAGService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_repository: VectorRepository,
        llm_service: LLMService,
        conversation_repository: ConversationRepository,
        message_repository: MessageRepository,
        *,
        compressor: ContextCompressor | None = None,
        prompt_builder: PromptBuilder | None = None,
        guard: PromptInjectionGuard | None = None,
        reranker: Reranker | None = None,
        query_router: QueryRouter | None = None,
        query_rewriter: QueryRewriter | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        rerank_enabled: bool | None = None,
        rerank_top_k: int | None = None,
        rerank_candidates: int | None = None,
        rerank_candidate_score_floor: float | None = None,
        rerank_score_threshold: float | None = None,
        routing_mode: str | None = None,
        history_limit: int | None = None,
        history_max_characters: int | None = None,
        answer_cache=None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_repository = vector_repository
        self.llm_service = llm_service
        self.conversation_repository = conversation_repository
        self.message_repository = message_repository

        self.compressor = compressor or ContextCompressor()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.guard = guard or PromptInjectionGuard()
        self.reranker = reranker or IdentityReranker()
        self.query_router = query_router or QueryRouter()
        self.query_rewriter = query_rewriter or QueryRewriter(llm_service)

        self.top_k = top_k or settings.RETRIEVAL_TOP_K
        self.score_threshold = (
            score_threshold if score_threshold is not None else settings.RETRIEVAL_SCORE_THRESHOLD
        )
        self.rerank_enabled = (
            rerank_enabled if rerank_enabled is not None else settings.RERANK_ENABLED
        )
        self.rerank_top_k = rerank_top_k or settings.RERANK_TOP_K
        self.rerank_candidates = rerank_candidates or settings.RERANK_CANDIDATES
        self.rerank_candidate_score_floor = (
            rerank_candidate_score_floor
            if rerank_candidate_score_floor is not None
            else settings.RERANK_CANDIDATE_SCORE_FLOOR
        )
        self.rerank_score_threshold = (
            rerank_score_threshold
            if rerank_score_threshold is not None
            else settings.RERANK_SCORE_THRESHOLD
        )
        self.routing_mode = routing_mode or settings.ROUTING_MODE
        self.history_limit = history_limit or settings.CONVERSATION_HISTORY_LIMIT
        if history_max_characters is not None:
            self.history_max_characters = history_max_characters
        else:
            self.history_max_characters = settings.CONVERSATION_HISTORY_MAX_CHARACTERS

        self._answer_cache = answer_cache
        if self._answer_cache is None and settings.RAG_CACHE_ENABLED:
            from src.core.redis_client import get_cache

            self._answer_cache = get_cache()

    def answer(
        self,
        question: str,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID | None = None,
    ) -> RAGResult:
        """Run the full RAG pipeline and persist the exchange."""
        # 1. Validate/sanitize the question (raises on injection patterns).
        cleaned = self.guard.validate_question(question)

        # 2. Resolve the conversation, enforcing ownership.
        conversation = self._resolve_conversation(conversation_id, user_id)

        # 3. Load history for routing decision (shared by both routes).
        history = self._load_history(conversation, user_id)

        # 4. Route: small-talk skips Qdrant; everything else is retrieval-gated.
        routing = self.query_router.route(cleaned, history)
        if not self._needs_retrieval(routing):
            return self._answer_chat(cleaned, user_id, conversation, history)

        # --- DOCUMENT route below (existing pipeline) ---

        # 4b. Optional Redis answer cache (RAG_CACHE_ENABLED): repeated
        # questions skip embedding + retrieval + LLM entirely, but the
        # exchange is still persisted with the cached provenance.
        cache_key = self._answer_cache_key(user_id, cleaned) if self._answer_cache else None
        cached = self._answer_cache.get_json(cache_key) if cache_key else None

        if cached is not None:
            answer = cached["answer"]
            refused = bool(cached["refused"])
            chunks = [ContextChunk(**chunk) for chunk in cached["chunks"]]
            logger.info(
                "RAG answer served from cache user=%s conversation=%s refused=%s",
                user_id, conversation.id if conversation else None, refused,
            )
        else:
            # 5-6. Rewrite follow-ups, embed + user-scoped search (+ rerank); only relevant results survive.
            results = self._retrieve(self.query_rewriter.rewrite(cleaned, history), user_id)
            if not results and not routing.explicit_document_reference:
                return self._answer_chat(cleaned, user_id, conversation, history)

            # 6b. Scan retrieved context for injection (uploads are untrusted).
            self._scan_context_for_injection(results, user_id)

            # 7. Compress the context into a character budget.
            compressed = self.compressor.compress(results)
            chunks = compressed.chunks

            # 8. Generate the answer (or refuse without calling the LLM).
            if not chunks:
                answer = INSUFFICIENT_CONTEXT_RESPONSE
                refused = True
                logger.info(
                    "RAG refused answer for user=%s conversation=%s: no relevant context",
                    user_id, conversation.id if conversation else None,
                )
            else:
                system_prompt, user_prompt = self.prompt_builder.build(
                    cleaned, compressed, history
                )
                answer = self.llm_service.complete(
                    [
                        LLMMessage(role="system", content=system_prompt),
                        LLMMessage(role="user", content=user_prompt),
                    ]
                )
                refused = False

            if cache_key is not None:
                self._answer_cache.set_json(
                    cache_key,
                    {
                        "answer": answer,
                        "refused": refused,
                        "chunks": [asdict(chunk) for chunk in chunks],
                    },
                    ttl=settings.RAG_CACHE_TTL_SECONDS,
                )

        # 9. Keep only the sources the answer cites (all of them if none are cited).
        sources = select_cited_sources(answer, self._numbered_sources(chunks))

        # 10. Persist the exchange (user + assistant messages).
        conversation, user_message, assistant_message = self._persist_exchange(
            conversation, cleaned, answer, sources, user_id
        )

        logger.info(
            "RAG answer generated for user=%s conversation=%s refused=%s sources=%d",
            user_id, conversation.id, refused, len(sources),
        )
        return RAGResult(
            answer=answer,
            conversation_id=conversation.id,
            user_message_id=user_message.id,
            assistant_message_id=assistant_message.id,
            refused=refused,
            sources=sources,
        )

    # ------------------------------------------------------------------
    # CHAT route — conversational reply without document retrieval
    # ------------------------------------------------------------------
    def _answer_chat(
        self,
        cleaned: str,
        user_id: uuid.UUID,
        conversation,
        history: list[HistoryItem],
    ) -> RAGResult:
        """Handle a CHAT-routed message: call LLM directly, skip Qdrant."""
        system_prompt, user_prompt = self.prompt_builder.build_conversational(cleaned, history)
        answer = self.llm_service.complete([
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ])

        sources: list[SourceRef] = []
        logger.info(
            "RAG chat reply for user=%s conversation=%s (no retrieval needed)",
            user_id, conversation.id if conversation else None,
        )

        conversation, user_message, assistant_message = self._persist_exchange(
            conversation, cleaned, answer, None, user_id
        )

        return RAGResult(
            answer=answer,
            conversation_id=conversation.id,
            user_message_id=user_message.id,
            assistant_message_id=assistant_message.id,
            refused=False,
            sources=sources,
        )

    # ------------------------------------------------------------------
    # Streaming CHAT route
    # ------------------------------------------------------------------
    def _answer_stream_chat(
        self,
        cleaned: str,
        user_id: uuid.UUID,
        conversation,
        history: list[HistoryItem],
    ) -> Iterator[dict]:
        """Handle a CHAT-routed streaming message: LLM stream, skip Qdrant."""
        system_prompt, user_prompt = self.prompt_builder.build_conversational(cleaned, history)
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        answer_chunks: list[str] = []
        try:
            for chunk in self.llm_service.complete_stream(messages):
                answer_chunks.append(chunk)
                yield {"type": "token", "content": chunk}
        except Exception as exc:
            logger.exception("Streaming LLM call failed for user=%s", user_id)
            yield {"type": "error", "content": "LLM generation failed."}
            return

        answer = "".join(answer_chunks).strip()
        logger.info(
            "RAG stream chat reply for user=%s conversation=%s (no retrieval needed)",
            user_id, conversation.id if conversation else None,
        )

        self._persist_exchange(conversation, cleaned, answer, None, user_id)

        yield {"type": "sources", "sources": []}

    # ------------------------------------------------------------------
    # Streaming variant
    # ------------------------------------------------------------------
    def answer_stream(
        self,
        question: str,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID | None = None,
    ) -> Iterator[dict]:
        """Yield SSE-ready dicts for a streaming RAG answer.

        Event types yielded:

        ``{"type": "token", "content": "..."}``
            Incremental text chunk from the LLM.  Multiple events are
            yielded as the model generates output.

        ``{"type": "sources", "sources": [...]}``
            Final event carrying the source citations.

        ``{"type": "error", "content": "..."}``
            Emitted on LLM or retrieval failure.  The stream is closed
            after this event.

        The same retrieval, reranking, compression, and persistence logic
        as ``answer()`` is used — only the LLM call is streamed.
        """
        # 1. Validate / sanitise.
        cleaned = self.guard.validate_question(question)

        # 2. Resolve conversation, enforcing ownership.
        conversation = self._resolve_conversation(conversation_id, user_id)

        # 3. Load history for routing decision.
        history = self._load_history(conversation, user_id)

        # 4. Route: small-talk skips Qdrant; everything else is retrieval-gated.
        routing = self.query_router.route(cleaned, history)
        if not self._needs_retrieval(routing):
            yield from self._answer_stream_chat(cleaned, user_id, conversation, history)
            return

        # --- DOCUMENT route below ---

        # 4b. Optional cache.
        cache_key = self._answer_cache_key(user_id, cleaned) if self._answer_cache else None
        cached = self._answer_cache.get_json(cache_key) if cache_key else None

        if cached is not None:
            # Cache hit — yield the full answer as a single token event.
            answer = cached["answer"]
            refused = bool(cached["refused"])
            chunks = [ContextChunk(**chunk) for chunk in cached["chunks"]]
            logger.info(
                "RAG stream served from cache user=%s conversation=%s refused=%s",
                user_id, conversation.id if conversation else None, refused,
            )
            yield {"type": "token", "content": answer}
        else:

            # 3-4. Rewrite follow-ups, embed + user-scoped search (+ rerank); only relevant results survive.
            results = self._retrieve(self.query_rewriter.rewrite(cleaned, history), user_id)
            if not results and not routing.explicit_document_reference:
                yield from self._answer_stream_chat(cleaned, user_id, conversation, history)
                return

            # 4b. Scan for injection in retrieved context.
            self._scan_context_for_injection(results, user_id)

            # 5. Compress.
            compressed = self.compressor.compress(results)
            chunks = compressed.chunks

            # 6. Generate or refuse.
            if not chunks:
                answer = INSUFFICIENT_CONTEXT_RESPONSE
                refused = True
                logger.info(
                    "RAG stream refused for user=%s conversation=%s: no relevant context",
                    user_id, conversation.id if conversation else None,
                )
                yield {"type": "token", "content": answer}
            else:
                system_prompt, user_prompt = self.prompt_builder.build(
                    cleaned, compressed, history
                )
                messages = [
                    LLMMessage(role="system", content=system_prompt),
                    LLMMessage(role="user", content=user_prompt),
                ]
                answer_chunks: list[str] = []
                try:
                    for chunk in self.llm_service.complete_stream(messages):
                        answer_chunks.append(chunk)
                        yield {"type": "token", "content": chunk}
                except Exception as exc:
                    logger.exception("Streaming LLM call failed for user=%s", user_id)
                    yield {"type": "error", "content": "LLM generation failed."}
                    return

                answer = "".join(answer_chunks).strip()
                refused = False

            if cache_key is not None:
                self._answer_cache.set_json(
                    cache_key,
                    {
                        "answer": answer,
                        "refused": refused,
                        "chunks": [asdict(chunk) for chunk in chunks],
                    },
                    ttl=settings.RAG_CACHE_TTL_SECONDS,
                )

        # 7. Keep only the cited sources (the full answer is known only now).
        sources = select_cited_sources(answer, self._numbered_sources(chunks))

        # 8. Persist the exchange.
        conversation, user_message, assistant_message = self._persist_exchange(
            conversation, cleaned, answer, sources, user_id
        )

        logger.info(
            "RAG stream completed for user=%s conversation=%s refused=%s sources=%d",
            user_id, conversation.id, refused, len(sources),
        )

        # 9. Final sources event.
        yield {
            "type": "sources",
            "sources": [
                {
                    "document_id": str(source.document_id),
                    "filename": source.filename,
                    "page": source.page_number,
                    "chunk_index": source.chunk_index,
                    "citation": source.citation,
                }
                for source in sources
            ],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _needs_retrieval(self, routing: RoutingResult) -> bool:
        if self.routing_mode == "heuristic":
            return routing.route is Route.DOCUMENT
        return routing.search_query is not None

    def _retrieve(self, query: str, user_id: uuid.UUID) -> list[SearchResult]:
        """Embed, search (always user-scoped) and rerank; returns only relevant results.

        Without reranking, ``RETRIEVAL_SCORE_THRESHOLD`` (cosine) is applied in Qdrant.
        With reranking, ``RERANK_CANDIDATES`` are fetched above a low cosine floor,
        reranked, and results scoring below ``RERANK_SCORE_THRESHOLD`` are dropped.
        """
        query_vector = self.embedding_service.embed_query(query)
        if not self.rerank_enabled:
            results = self.vector_repository.search(
                query_vector, user_id, query_text=query,
                limit=self.top_k, score_threshold=self.score_threshold,
            )
            return self.reranker.rerank(query, results, top_k=self.top_k)

        candidates = self.vector_repository.search(
            query_vector,
            user_id,
            query_text=query,
            limit=self.rerank_candidates,
            score_threshold=self.rerank_candidate_score_floor,
        )
        reranked = self.reranker.rerank(query, candidates, top_k=self.rerank_top_k)
        # Reranker order supersedes the hybrid RRF order: clear rank_score so the
        # compressor's rank_score-first sort does not undo the rerank.
        return [
            replace(result, rank_score=None)
            for result in reranked
            if result.score >= self.rerank_score_threshold
        ]

    @staticmethod
    def _answer_cache_key(user_id: uuid.UUID, cleaned_question: str) -> str:
        """Cache key for a (user, question) answer. User-scoped by construction."""
        digest = hashlib.sha256(f"{user_id}|{cleaned_question}".encode("utf-8")).hexdigest()
        return f"rag:answer:{digest}"

    def _resolve_conversation(
        self, conversation_id: uuid.UUID | None, user_id: uuid.UUID
    ) -> Conversation | None:
        if conversation_id is None:
            return None
        conversation = self.conversation_repository.get_by_id_for_user(conversation_id, user_id)
        if conversation is None:
            raise ConversationNotFoundException()
        return conversation

    def _persist_exchange(
        self,
        conversation: Conversation | None,
        cleaned: str,
        answer: str,
        sources: Sequence[SourceRef] | None,
        user_id: uuid.UUID,
    ) -> tuple[Conversation, Message, Message]:
        """Persist the user + assistant messages; ``sources=None`` stores no provenance."""
        conversation = self._ensure_conversation(conversation, cleaned, user_id)
        user_message = self.message_repository.create(
            Message(
                conversation_id=conversation.id,
                user_id=user_id,
                role=MessageRole.USER,
                content=cleaned,
            )
        )
        assistant_message = self.message_repository.create(
            Message(
                conversation_id=conversation.id,
                user_id=user_id,
                role=MessageRole.ASSISTANT,
                content=answer,
                retrieval_metadata=self._serialize_sources(sources or []),
            )
        )
        return conversation, user_message, assistant_message

    def _ensure_conversation(
        self,
        conversation: Conversation | None,
        question: str,
        user_id: uuid.UUID,
    ) -> Conversation:
        if conversation is not None:
            return conversation
        title = (question[:80] or "New conversation")
        return self.conversation_repository.create(
            Conversation(user_id=user_id, title=title)
        )

    def _load_history(
        self, conversation: Conversation | None, user_id: uuid.UUID
    ) -> list[HistoryItem]:
        if conversation is None:
            return []
        messages = self.message_repository.list_for_conversation(
            conversation.id, user_id, limit=self.history_limit, offset=0
        )
        history = [
            HistoryItem(
                role=message.role.value,
                content=message.content,
                retrieval_metadata=message.retrieval_metadata,
            )
            for message in messages
        ]
        return self._truncate_history(history)

    def _truncate_history(self, history: list[HistoryItem]) -> list[HistoryItem]:
        """Trim history to fit the character budget, keeping the most recent messages.

        Messages are iterated from newest to oldest; once the running
        total exceeds ``self.history_max_characters`` the remaining
        (older) messages are dropped.  A budget of 0 disables the cap.
        """
        if not history or self.history_max_characters <= 0:
            return history
        total = 0
        keep = 0
        for i in range(len(history) - 1, -1, -1):
            total += len(history[i].content)
            if total > self.history_max_characters:
                break
            keep = i
        return history[keep:]

    def _scan_context_for_injection(self, results: Sequence, user_id: uuid.UUID) -> None:
        """Log any injection patterns found inside retrieved chunks.

        Uploaded documents are untrusted input, so retrieved context is
        scanned for the same directive patterns that would reject a user
        question. The prompt-level defenses (system prompt + `<context>`
        delimiters built by PromptBuilder) remain the primary layer; this
        scan exists so an injected document is flagged in the audit trail
        instead of silently relying on the model's behavior.

        Chunks are NOT dropped here: the patterns are high-precision but
        a legitimate document discussing prompt injection legitimately
        contains them, and dropping would silently corrupt retrieval.
        """
        for result in results:
            match = self.guard.scan(result.content)
            if match is None:
                continue
            logger.warning(
                "Context injection pattern detected in retrieved chunk "
                "user=%s document_id=%s filename=%s pattern=%s severity=%s matched=%r",
                user_id,
                result.document_id,
                result.filename,
                match.pattern_key,
                match.severity.value,
                match.matched_text,
            )

    @staticmethod
    def _numbered_sources(chunks: Sequence[ContextChunk]) -> list[SourceRef]:
        """SourceRefs numbered 1..n exactly as PromptBuilder labels the <source id> tags."""
        return [
            SourceRef(
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
                snippet=chunk.content[:500],
                citation=number,
            )
            for number, chunk in enumerate(chunks, start=1)
        ]

    @staticmethod
    def _serialize_sources(sources: Sequence[SourceRef]) -> list[dict] | None:
        """Persistable JSON form of the retrieval provenance for a message."""
        if not sources:
            return None
        return [
            {
                "document_id": source.document_id,
                "filename": source.filename,
                "page_number": source.page_number,
                "chunk_index": source.chunk_index,
                "score": source.score,
                "snippet": source.snippet,
                "citation": source.citation,
            }
            for source in sources
        ]


def build_rag_service(db) -> RAGService:
    """Factory for use from FastAPI deps / workers."""
    from src.rag.rerankers import build_reranker
    from src.vectorstore.qdrant_client import get_qdrant_client

    return RAGService(
        embedding_service=EmbeddingService(),
        vector_repository=VectorRepository(get_qdrant_client()),
        llm_service=LLMService(),
        conversation_repository=ConversationRepository(db),
        message_repository=MessageRepository(db),
        reranker=build_reranker(),
        query_router=QueryRouter(),
    )
