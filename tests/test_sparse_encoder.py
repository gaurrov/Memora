"""
Unit tests for the dependency-free sparse encoder (src/rag/sparse).

Covers identifier-preserving tokenization, NFKC normalization, stopwords and
stemming, hash-index stability across processes (blake2b, never Python's
salted hash()), BM25 document weights, and binary query weights.
"""
import pytest

from src.rag.sparse import BM25SparseEncoder, tokenize
from src.rag.sparse.bm25_encoder import term_index


class TestTokenization:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("ERR-4021", ["err-4021", "err", "4021"]),
            ("LX-88213", ["lx-88213", "lx", "88213"]),
            ("svc-payments-kms-07", ["svc-payments-kms-07", "svc", "payment", "kms", "07"]),
        ],
    )
    def test_identifier_kept_whole_with_sub_parts(self, text, expected):
        assert tokenize(text) == expected

    def test_email_kept_whole_and_split(self):
        tokens = tokenize("Contact john.doe@example.com today")
        assert "john.doe@example.com" in tokens
        assert {"john", "doe", "example", "com"} <= set(tokens)

    def test_version_number_kept_whole(self):
        tokens = tokenize("upgrade to v2.3.1")
        assert tokenize("v2.3.1") == ["v2.3.1", "v2", "3", "1"]
        assert "v2.3.1" in tokens

    def test_nfkc_normalizes_fullwidth_identifier(self):
        assert tokenize("ＥＲＲ－４０２１") == tokenize("ERR-4021")

    def test_stopwords_removed_but_negation_kept(self):
        tokens = tokenize("the refund is not in the policy")
        assert "the" not in tokens and "is" not in tokens
        assert "not" in tokens

    def test_plain_words_are_lowercased_and_lightly_stemmed(self):
        assert tokenize("Payments") == ["payment"]
        assert tokenize("retries") == ["retry"]
        assert tokenize("access") == ["access"]

    def test_empty_and_stopword_only_input(self):
        assert tokenize("") == []
        assert tokenize("the and of") == []


class TestIndexStability:
    def test_index_is_blake2b_little_endian_uint32(self):
        assert term_index("err-4021") == 321336377

    def test_index_is_within_uint32_and_deterministic(self):
        first = [term_index(t) for t in tokenize("LX-88213 svc-payments-kms-07")]
        assert first == [term_index(t) for t in tokenize("LX-88213 svc-payments-kms-07")]
        assert all(0 <= i < 2**32 for i in first)


class TestDocumentEncoding:
    def test_indices_sorted_unique_and_match_tokens(self):
        encoder = BM25SparseEncoder(k1=1.2, b=0.75, avg_doc_length=10)
        indices, values = encoder.encode_document("err-4021 err-4021 timeout")
        assert indices == sorted(set(indices))
        assert len(indices) == len(values)
        assert term_index("err-4021") in indices

    def test_term_frequency_saturates(self):
        encoder = BM25SparseEncoder(k1=1.2, b=0.0, avg_doc_length=10)
        one = dict(zip(*encoder.encode_document("ERR-4021")))[term_index("err-4021")]
        three = dict(zip(*encoder.encode_document("ERR-4021 ERR-4021 ERR-4021")))[term_index("err-4021")]
        assert one < three < 3 * one

    def test_longer_document_is_length_normalized_down(self):
        encoder = BM25SparseEncoder(k1=1.2, b=0.75, avg_doc_length=5)
        short = dict(zip(*encoder.encode_document("ERR-4021 alpha")))[term_index("err-4021")]
        long_text = "ERR-4021 " + " ".join(f"word{i}" for i in range(40))
        long = dict(zip(*encoder.encode_document(long_text)))[term_index("err-4021")]
        assert long < short

    def test_empty_document(self):
        assert BM25SparseEncoder().encode_document("the of") == ([], [])


class TestQueryEncoding:
    def test_query_weights_are_binary_and_distinct(self):
        encoder = BM25SparseEncoder()
        indices, values = encoder.encode_query("ERR-4021 err-4021 timeout")
        assert values == [1.0] * len(indices)
        assert indices == sorted(set(indices))
        assert term_index("err-4021") in indices

    def test_query_without_terms(self):
        assert BM25SparseEncoder().encode_query("the and of is") == ([], [])
