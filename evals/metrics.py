"""
Pure retrieval metrics for the evaluation harness. No I/O, no models.

A *ranking* is the retrieved chunks in rank order, each represented by the
set of relevance-target indices it satisfies (an empty set = irrelevant).
Targets are the `relevant` entries of a dataset question, indexed 0..n-1.
"""
import math
from collections.abc import Iterable, Sequence

Ranking = Sequence[frozenset[int]]
Target = tuple[str, str]  # (filename, snippet that must appear in the chunk)
Chunk = tuple[str, str]  # (filename, chunk content)


def match_ranking(chunks: Iterable[Chunk], targets: Sequence[Target]) -> list[frozenset[int]]:
    """Mark each chunk with the targets it satisfies (filename equal and snippet contained)."""
    return [
        frozenset(i for i, (doc, snippet) in enumerate(targets) if filename == doc and snippet in content)
        for filename, content in chunks
    ]


def recall_at_k(ranking: Ranking, n_targets: int, k: int) -> float | None:
    """Fraction of targets covered by the top-k chunks. None when there are no targets."""
    if n_targets == 0:
        return None
    covered: set[int] = set().union(*ranking[:k])
    return len(covered) / n_targets


def precision_at_k(ranking: Ranking, k: int) -> float | None:
    """Share of the top-k chunks that are relevant. Denominator is k (not the returned count)."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = sum(1 for hits in ranking[:k] if hits)
    return relevant / k


def mrr(ranking: Ranking) -> float:
    """Reciprocal rank of the first relevant chunk (0.0 when none is relevant)."""
    for position, hits in enumerate(ranking, start=1):
        if hits:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranking: Ranking, n_targets: int, k: int) -> float | None:
    """Binary-gain nDCG@k where each target can be credited at most once. None without targets."""
    if n_targets == 0:
        return None
    credited: set[int] = set()
    dcg = 0.0
    for position, hits in enumerate(ranking[:k]):
        new = hits - credited
        if new:
            dcg += 1.0 / math.log2(position + 2)
            credited |= new
    idcg = sum(1.0 / math.log2(position + 2) for position in range(min(n_targets, k)))
    return dcg / idcg


def abstention_accuracy(retrieved_counts: Sequence[int]) -> float | None:
    """Share of unanswerable questions that returned zero results above threshold."""
    if not retrieved_counts:
        return None
    return sum(1 for count in retrieved_counts if count == 0) / len(retrieved_counts)


def mean(values: Iterable[float | None]) -> float | None:
    """Mean over the non-None values; None if there are none."""
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None
