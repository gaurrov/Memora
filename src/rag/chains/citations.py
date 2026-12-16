"""
Inline citation parsing for grounded answers.

The answering model cites context sources as ``[n]``, ``[n, m]``, ``[n-m]``
or ``[n][m]`` (numbers match the ``<source id="n">`` tags in the prompt).
This module extracts those numbers from the answer and returns only the
sources actually cited, keeping their original numbers so the inline markers
stay valid. Code spans are ignored so ``arr[0]`` in code is not a citation.
"""
import logging
import re
from typing import Protocol, Sequence, TypeVar

logger = logging.getLogger("second_brain.rag")

_MAX_RANGE_SPAN = 20
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_MARKER = re.compile(r"\[\s*(\d+(?:\s*[-–,]\s*\d+)*)\s*\]")
_RANGE_SEP = re.compile(r"\s*[-–]\s*")
_LIST_SEP = re.compile(r"\s*,\s*")


class Citable(Protocol):
    citation: int | None


SourceT = TypeVar("SourceT", bound=Citable)


def extract_citation_numbers(answer: str) -> list[int]:
    """Cited source numbers in first-appearance order, without duplicates."""
    prose = _CODE.sub(" ", answer)
    numbers: list[int] = []
    for group in _MARKER.findall(prose):
        for part in _LIST_SEP.split(group):
            if _RANGE_SEP.search(part):
                low, high = (int(value) for value in _RANGE_SEP.split(part, maxsplit=1))
                if low <= high <= low + _MAX_RANGE_SPAN:
                    numbers.extend(range(low, high + 1))
            else:
                numbers.append(int(part))
    return list(dict.fromkeys(numbers))


def select_cited_sources(answer: str, sources: Sequence[SourceT]) -> list[SourceT]:
    """Return the cited subset (first-citation order, original numbers kept).

    Falls back to ALL sources when the answer cites nothing valid, so a
    grounded answer never comes back with an empty source list.
    """
    by_number = {source.citation: source for source in sources}
    cited = [by_number[n] for n in extract_citation_numbers(answer) if n in by_number]
    if cited:
        return cited
    if sources:
        logger.info("Grounded answer has no valid citation markers; returning all %d sources", len(sources))
    return list(sources)
