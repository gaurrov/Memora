"""Unit tests for the retrieval evaluation metrics (pure functions, no models)."""
import math

import pytest

from evals.metrics import (
    abstention_accuracy,
    match_ranking,
    mean,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def fs(*items: int) -> frozenset[int]:
    return frozenset(items)


NONE = frozenset()


def test_match_ranking_requires_filename_and_snippet() -> None:
    targets = [("a.md", "ERR-4021"), ("b.txt", "Check-in from 15:00")]
    chunks = [
        ("a.md", "code ERR-4021 means conflict"),
        ("b.md", "code ERR-4021 means conflict"),  # wrong filename
        ("b.txt", "Check-in from 15:00 sharp"),
        ("b.txt", "unrelated"),
    ]
    assert match_ranking(chunks, targets) == [fs(0), NONE, fs(1), NONE]


def test_recall_counts_distinct_targets_in_top_k() -> None:
    ranking = [fs(0), fs(0), fs(1), NONE]
    assert recall_at_k(ranking, n_targets=2, k=1) == 0.5
    assert recall_at_k(ranking, n_targets=2, k=2) == 0.5  # duplicate hit not double counted
    assert recall_at_k(ranking, n_targets=2, k=3) == 1.0


def test_recall_none_without_targets() -> None:
    assert recall_at_k([NONE], n_targets=0, k=5) is None


def test_precision_divides_by_k() -> None:
    ranking = [fs(0), NONE, fs(0)]
    assert precision_at_k(ranking, k=2) == 0.5
    assert precision_at_k(ranking, k=4) == 0.5  # short ranking still divided by k


def test_precision_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError):
        precision_at_k([fs(0)], k=0)


def test_mrr_reciprocal_rank_of_first_hit() -> None:
    assert mrr([NONE, NONE, fs(0)]) == pytest.approx(1 / 3)
    assert mrr([fs(1), fs(0)]) == 1.0
    assert mrr([NONE, NONE]) == 0.0
    assert mrr([]) == 0.0


def test_ndcg_perfect_ranking_is_one() -> None:
    assert ndcg_at_k([fs(0), fs(1), NONE], n_targets=2, k=3) == pytest.approx(1.0)


def test_ndcg_penalises_late_hits() -> None:
    expected = 1 / math.log2(3)  # hit at rank 2; ideal DCG for one target is 1/log2(2) = 1
    assert ndcg_at_k([NONE, fs(0)], n_targets=1, k=2) == pytest.approx(expected)


def test_ndcg_credits_each_target_once() -> None:
    # Two chunks both satisfy target 0; only one credit, so nDCG stays below 1 for 2 targets.
    value = ndcg_at_k([fs(0), fs(0)], n_targets=2, k=2)
    assert value == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_ndcg_none_without_targets_and_zero_when_missed() -> None:
    assert ndcg_at_k([NONE], n_targets=0, k=3) is None
    assert ndcg_at_k([NONE, NONE], n_targets=1, k=2) == 0.0


def test_abstention_accuracy_is_share_of_empty_results() -> None:
    assert abstention_accuracy([0, 0, 3, 0]) == 0.75
    assert abstention_accuracy([]) is None


def test_mean_skips_none() -> None:
    assert mean([1.0, None, 0.5]) == 0.75
    assert mean([None]) is None
    assert mean([]) is None
