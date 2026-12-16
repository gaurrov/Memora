"""
Deterministic BM25-style sparse encoder.

Documents: value = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl)).
Queries:   binary weights (1.0 per distinct term).
IDF is NOT computed here: the Qdrant sparse field is created with
`Modifier.IDF`, so the server applies IDF to both sides at search time.

Indices are a blake2b hash of the token (not Python's salted `hash()`), so
they are stable across processes and restarts. Collisions in the 32-bit space
are summed, which is harmless at this scale.
"""
import hashlib
import re
import unicodedata
from collections import Counter

from src.core.config import settings

# Identifiers stay intact: "ERR-4021", "LX-88213", "svc-payments-kms-07",
# "john.doe@example.com", "v2.3.1". Separators are kept inside the token.
_TOKEN = re.compile(r"\w+(?:[._@+\-/:#]\w+)*")
_PART_SPLIT = re.compile(r"[\W_]+")
_SEPARATED = re.compile(r"[._@+\-/:#]")
_STOPWORDS = frozenset(
    "a an and are as at be been by for from has have in is it its of on or "
    "that the this to was were will with".split()
)


def _stem(word: str) -> str:
    """Light suffix stripping for plain alphabetic words only (identifiers untouched)."""
    if not word.isalpha() or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """
    NFKC + lowercase, then emit each identifier whole (`err-4021`) plus its
    sub-parts (`err`, `4021`) so both exact IDs and partial matches hit.
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in _TOKEN.finditer(normalized):
        raw = match.group(0)
        if _SEPARATED.search(raw):
            tokens.append(raw)
            parts = (p for p in _PART_SPLIT.split(raw) if p)
        else:
            parts = (raw,)
        tokens.extend(_stem(p) for p in parts if p not in _STOPWORDS)
    return tokens


def term_index(token: str) -> int:
    """Stable uint32 index for a token (blake2b, little-endian)."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "little")


class BM25SparseEncoder:
    def __init__(
        self,
        k1: float | None = None,
        b: float | None = None,
        avg_doc_length: float | None = None,
    ) -> None:
        self.k1 = settings.SPARSE_BM25_K1 if k1 is None else k1
        self.b = settings.SPARSE_BM25_B if b is None else b
        self.avg_doc_length = settings.SPARSE_AVG_DOC_LENGTH if avg_doc_length is None else avg_doc_length

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        """Sorted (indices, values) with BM25 term-frequency saturation and length normalization."""
        tokens = tokenize(text)
        if not tokens:
            return [], []
        length_norm = 1 - self.b + self.b * len(tokens) / max(self.avg_doc_length, 1e-9)
        weights: Counter[int] = Counter()
        for token, tf in Counter(tokens).items():
            weights[term_index(token)] += tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        indices = sorted(weights)
        return indices, [weights[i] for i in indices]

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        """Sorted distinct indices with binary weights (IDF is applied server-side)."""
        indices = sorted({term_index(token) for token in tokenize(text)})
        return indices, [1.0] * len(indices)
