"""
Unit tests for CrossEncoderReranker.

A fake ``sentence_transformers`` module is injected into ``sys.modules`` so
the lazy CrossEncoder import resolves to a stub; no weights are downloaded.
"""
import sys
import types
from dataclasses import replace

import pytest

from src.rag.rerankers import cross_encoder_reranker as reranker_module
from src.rag.rerankers.cross_encoder_reranker import CrossEncoderReranker
from src.repositories.vector_repository import SearchResult


def _result(content: str) -> SearchResult:
    return SearchResult(
        point_id=content,
        score=0.0,
        user_id="user",
        document_id="doc",
        filename="file.pdf",
        page_number=None,
        chunk_index=0,
        content=content,
        timestamp=None,
    )


@pytest.fixture
def loads(monkeypatch) -> list[str]:
    """Fake CrossEncoder whose score is the chunk content parsed as a float."""
    loaded: list[str] = []

    class FakeCrossEncoder:
        def __init__(self, model_name: str) -> None:
            loaded.append(model_name)

        def predict(self, pairs, show_progress_bar: bool = False) -> list[float]:
            return [float(content) for _, content in pairs]

    fake_module = types.SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reranker_module._load_cross_encoder.cache_clear()
    yield loaded
    reranker_module._load_cross_encoder.cache_clear()


def test_same_model_name_loads_once(loads):
    CrossEncoderReranker("model-a").rerank("q", [_result("0.1")], top_k=1)
    CrossEncoderReranker("model-a").rerank("q", [_result("0.2")], top_k=1)
    assert loads == ["model-a"]


def test_different_model_names_load_separately(loads):
    CrossEncoderReranker("model-a").model
    CrossEncoderReranker("model-b").model
    assert loads == ["model-a", "model-b"]


def test_rerank_orders_by_score_and_respects_top_k(loads):
    results = [_result("0.2"), _result("0.9"), _result("0.5")]
    ranked = CrossEncoderReranker("model-a").rerank("q", results, top_k=2)
    assert [result.content for result in ranked] == ["0.9", "0.5"]


def test_rerank_scores_survive_context_compression(loads):
    """The compressor sorts by score; rerank order must not be undone by it."""
    from src.rag.context.compressor import ContextCompressor

    # Vector scores say A > B; the cross-encoder says B >> A.
    a = replace(_result("-3.0"), point_id="a", score=0.9)
    b = replace(_result("4.0"), point_id="b", score=0.5)
    ranked = CrossEncoderReranker("model-a").rerank("q", [a, b], top_k=2)

    assert [r.point_id for r in ranked] == ["b", "a"]
    assert all(0.0 < r.score < 1.0 for r in ranked)
    compressed = ContextCompressor(max_characters=10_000, dedupe_threshold=0.99).compress(ranked)
    assert [chunk.content for chunk in compressed.chunks] == ["4.0", "-3.0"]


def test_rerank_empty_input_returns_empty_without_loading(loads):
    assert CrossEncoderReranker("model-a").rerank("q", [], top_k=3) == []
    assert loads == []


def test_rerank_settings_are_range_validated():
    from pydantic import ValidationError

    from src.core.config import Settings

    with pytest.raises(ValidationError):
        Settings(RERANK_SCORE_THRESHOLD=1.5)
    with pytest.raises(ValidationError):
        Settings(RERANK_CANDIDATE_SCORE_FLOOR=-1.5)
    with pytest.raises(ValidationError):
        Settings(RERANK_CANDIDATES=0)
