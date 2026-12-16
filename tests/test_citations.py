"""Unit tests for inline citation parsing and cited-source selection."""
from dataclasses import dataclass

import pytest

from src.rag.chains.citations import extract_citation_numbers, select_cited_sources


@dataclass(frozen=True)
class _Source:
    name: str
    citation: int | None


SOURCES = [_Source("a", 1), _Source("b", 2), _Source("c", 3)]


class TestExtractCitationNumbers:
    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("Blue [1].", [1]),
            ("Two sources [1, 2].", [1, 2]),
            ("Adjacent [1][3].", [1, 3]),
            ("Range [1-3] works.", [1, 2, 3]),
            ("En dash [1–2].", [1, 2]),
            ("Spaced [ 2 ].", [2]),
            ("Repeated [1] and [1].", [1]),
            ("Order [3] then [1].", [3, 1]),
            ("No markers at all.", []),
            ("Letters [a] are not citations.", []),
        ],
    )
    def test_parses_markers(self, answer, expected):
        assert extract_citation_numbers(answer) == expected

    def test_reversed_range_is_ignored(self):
        assert extract_citation_numbers("Bad [3-1].") == []

    def test_oversized_range_is_ignored(self):
        assert extract_citation_numbers("Bad [1-500].") == []

    def test_code_spans_are_not_citations(self):
        assert extract_citation_numbers("Use `items[0]` here [2].") == [2]

    def test_fenced_code_blocks_are_not_citations(self):
        answer = "Example:\n```python\nx = data[5]\n```\nAnswer [1]."
        assert extract_citation_numbers(answer) == [1]


class TestSelectCitedSources:
    def test_returns_only_cited_sources_in_first_citation_order_with_numbers(self):
        cited = select_cited_sources("C first [3], then A [1][3].", SOURCES)
        assert [(s.name, s.citation) for s in cited] == [("c", 3), ("a", 1)]

    def test_out_of_range_numbers_are_ignored_for_valid_ones(self):
        cited = select_cited_sources("Only B [2] and junk [42].", SOURCES)
        assert [(s.name, s.citation) for s in cited] == [("b", 2)]

    def test_no_citations_falls_back_to_all_sources(self):
        assert select_cited_sources("No markers.", SOURCES) == SOURCES

    def test_only_invalid_citations_fall_back_to_all_sources(self):
        assert select_cited_sources("Bad [9].", SOURCES) == SOURCES

    def test_no_sources_returns_empty(self):
        assert select_cited_sources("Anything [1].", []) == []
