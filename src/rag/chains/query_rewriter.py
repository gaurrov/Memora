"""
History-aware query rewriting for retrieval.

A follow-up such as "what about the second one?" embeds poorly on its own.
When the conversation has history, this rewrites the message into a
standalone search query with a small, cheap model. The rewrite is used ONLY
for embedding and vector search; the answering prompt still carries the
original question plus history, and the answer cache keys on the original.

Every failure path (disabled, no history, not a follow-up, LLM error or
timeout, empty / overlong output, injection-flagged output) falls back to
the original question. Rewriting never fails a request.
"""
import logging
import re
from typing import Sequence

from src.core.config import settings
from src.rag.chains.injection_guard import InjectionSeverity, PromptInjectionGuard
from src.rag.chains.prompt_builder import HistoryItem, neutralize_delimiters
from src.services.llm_service import LLMMessage, LLMService

logger = logging.getLogger("second_brain.rag")

_MAX_FOLLOWUP_WORDS = 12
_MAX_QUERY_CHARS = 300
_HISTORY_TURNS = 4
_HISTORY_TURN_CHARS = 300

_DEICTIC = re.compile(
    r"\b(?:it|its|it's|that|this|those|these|they|them|their|he|she|his|her|"
    r"also|more|another|one|ones|what about|how about|"
    r"the (?:first|second|third|last|previous|other|former|latter))\b",
    re.IGNORECASE,
)

REWRITE_SYSTEM_PROMPT = (
    "You rewrite a follow-up message into a standalone search query for a "
    "document search engine. Use the <history> only to resolve references "
    "such as 'it', 'that' or 'the second one'. Output ONLY the query on one "
    "line: no answer, no quotes, no explanation. If the message already "
    "stands alone, output it unchanged."
)


def is_followup(message: str, history: Sequence[HistoryItem] | None) -> bool:
    """True when there is prior conversation and the message is short or deictic."""
    if not history or not any(item.content for item in history):
        return False
    return len(message.split()) <= _MAX_FOLLOWUP_WORDS or _DEICTIC.search(message) is not None


class QueryRewriter:
    def __init__(
        self,
        llm_service: LLMService,
        *,
        guard: PromptInjectionGuard | None = None,
        enabled: bool | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.llm = llm_service
        self.guard = guard or PromptInjectionGuard()
        self.enabled = enabled if enabled is not None else settings.QUERY_REWRITE_ENABLED
        self.model = model or settings.QUERY_REWRITE_MODEL
        self.timeout_seconds = timeout_seconds or settings.QUERY_REWRITE_TIMEOUT_SECONDS
        self.max_tokens = max_tokens or settings.QUERY_REWRITE_MAX_TOKENS

    def rewrite(self, question: str, history: Sequence[HistoryItem] | None) -> str:
        """Return a standalone retrieval query, or ``question`` unchanged on any fallback."""
        if not self.enabled or not is_followup(question, history):
            return question
        messages = [
            LLMMessage(role="system", content=REWRITE_SYSTEM_PROMPT),
            LLMMessage(role="user", content=self._user_prompt(question, history or [])),
        ]
        try:
            # Single attempt: rewriting is best-effort with a latency budget, so
            # the retrying `complete()` would multiply the timeout on failures.
            raw = self.llm.complete_once(
                messages,
                model=self.model,
                max_tokens=self.max_tokens,
                timeout_seconds=self.timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - rewriting must never fail the request
            logger.info("Query rewrite failed, using original question: %s", exc)
            return question

        rewritten = self._sanitize(raw or "")
        if not rewritten:
            logger.info("Query rewrite rejected, using original question")
            return question
        logger.info("Query rewritten for retrieval: original=%r rewritten=%r", question, rewritten)
        return rewritten

    def _sanitize(self, raw: str) -> str:
        text = " ".join(raw.split()).strip("\"'` ")
        if not text or len(text) > _MAX_QUERY_CHARS:
            return ""
        text = self.guard.clean_question(text)
        match = self.guard.scan(text)
        if match is not None and match.severity is InjectionSeverity.HIGH:
            logger.warning("Query rewrite flagged by injection guard (pattern=%s)", match.pattern_key)
            return ""
        return text

    @staticmethod
    def _user_prompt(question: str, history: Sequence[HistoryItem]) -> str:
        turns = [
            f"[{item.role}]: {neutralize_delimiters(item.content[:_HISTORY_TURN_CHARS])}"
            for item in history[-_HISTORY_TURNS:]
        ]
        return (
            "<history>\n" + "\n".join(turns) + "\n</history>\n\n"
            f"<question>\n{neutralize_delimiters(question)}\n</question>"
        )
