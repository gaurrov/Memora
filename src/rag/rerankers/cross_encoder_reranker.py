"""
Cross-encoder reranker (optional).

Uses a sentence-transformers `CrossEncoder` to score each (query, chunk)
pair directly, which is substantially more accurate than vector-only
similarity for judging "does this chunk actually answer the question".

Gated behind `RERANK_ENABLED` (default false) because loading a second
model costs RAM. The model is imported lazily and cached per process by
model name so this module can be imported (and unit-tested) without any
model weights.
"""
import logging
import math
import threading
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, Sequence

from src.core.config import settings
from src.repositories.vector_repository import SearchResult

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger("second_brain.reranker")

_load_lock = threading.Lock()


@lru_cache(maxsize=4)
def _load_cross_encoder(model_name: str) -> "CrossEncoder":
    """Process-wide CrossEncoder cache keyed by model name; loaded once."""
    from sentence_transformers import CrossEncoder  # lazy: no weights unless used

    logger.info("Loading cross-encoder reranker %s", model_name)
    return CrossEncoder(model_name)


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.RERANK_MODEL_NAME

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        if not results:
            return []
        model = self._get_model()
        pairs = [(query, result.content) for result in results]
        logits = model.predict(pairs, show_progress_bar=False)
        # Carry the cross-encoder relevance (sigmoid -> 0..1) as the result's
        # score: ContextCompressor re-sorts by `score`, so keeping the vector
        # similarity here would silently undo the rerank.
        rescored = [
            replace(result, score=1.0 / (1.0 + math.exp(-float(logit))))
            for logit, result in zip(logits, results)
        ]
        return sorted(rescored, key=lambda result: result.score, reverse=True)[:top_k]

    @property
    def model(self):
        """Lazily loaded (and cached) CrossEncoder instance."""
        return self._get_model()

    def _get_model(self) -> "CrossEncoder":
        with _load_lock:
            return _load_cross_encoder(self.model_name)
