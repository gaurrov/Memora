"""
Vector repository — the ONLY module that talks to Qdrant for chunk
storage/retrieval/deletion.

CRITICAL ISOLATION RULE: `upsert_chunks` always writes `user_id` into
every point's payload, and every delete/search path always filters by
`user_id`. There is intentionally no method that deletes or searches by
`document_id` alone — see the docstrings below.

Every payload carries:
    {user_id, document_id, filename, page_number, chunk_index,
     content, timestamp}

where `timestamp` is the ISO-8601 UTC ingestion time. `user_id` and
`document_id` (plus the other filterable fields) have payload indexes
provisioned by `src.vectorstore.collection_manager`.

Two collection layouts are supported, detected per collection at runtime:
  * hybrid (new): named vectors "dense" (cosine) + sparse "sparse" (IDF);
    points carry both, and `search(..., query_text=...)` fuses them with RRF.
  * legacy: one unnamed dense vector; dense-only search, `query_text` ignored.
"""
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.core.config import settings
from src.core.metrics import (
    vector_operation_duration_seconds,
    vector_operations_total,
    vector_points_upserted_total,
)
from src.rag.sparse import BM25SparseEncoder
from src.rag.splitters.text_splitter import TextChunk
from src.utils.retry import retry
from src.vectorstore.collection_manager import DENSE_VECTOR, SPARSE_VECTOR, is_hybrid_collection

logger = logging.getLogger("second_brain.vector_repository")


# Fixed namespace for deterministic point ids. Changing it orphans existing
# points from the previous scheme, so treat it as a permanent constant.
POINT_ID_NAMESPACE = uuid.UUID("3b7e9c1a-5d2f-4e8b-9a61-0c4f7d2e8b15")


def point_id_for(document_id: uuid.UUID, chunk_index: int) -> str:
    """Stable Qdrant point id: a retry or re-ingest overwrites, never duplicates."""
    return str(uuid.uuid5(POINT_ID_NAMESPACE, f"{document_id}:{chunk_index}"))


def _is_retryable_qdrant_error(exc: BaseException) -> bool:
    """Transient Qdrant failures (transport + 5xx) are retried; 4xx are not."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError, BrokenPipeError)):
        return True
    try:
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

        if isinstance(exc, ResponseHandlingException):
            return True
        if isinstance(exc, UnexpectedResponse):
            code = getattr(exc, "status_code", None)
            return code is None or code >= 500
    except ImportError:
        pass
    return False


@dataclass(frozen=True)
class SearchResult:
    """
    A single point returned by a similarity search, fully typed.

    `score` is always the DENSE cosine similarity of the point (comparable
    with RETRIEVAL_SCORE_THRESHOLD, even for hybrid results). `rank_score` is
    set only by hybrid search: the RRF fusion score that defines result order.
    """

    point_id: str
    score: float
    user_id: str
    document_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    content: str
    timestamp: str | None
    rank_score: float | None = None


def _utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string, e.g. 2026-07-31T12:00:00+00:00."""
    return datetime.now(timezone.utc).isoformat()


class VectorRepository:
    def __init__(self, client: QdrantClient, collection_name: str | None = None) -> None:
        self.client = client
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        self._hybrid: bool | None = None
        self._sparse = BM25SparseEncoder()

    def _is_hybrid(self) -> bool:
        """Collection layout, detected once per repository instance and cached."""
        if self._hybrid is None:
            self._hybrid = is_hybrid_collection(self.client.get_collection(self.collection_name))
            if not self._hybrid:
                logger.warning(
                    "Collection '%s' uses the legacy dense-only layout; hybrid search is unavailable. "
                    "Reindex with `python -m src.vectorstore.reindex --version v2 --swap` to enable it.",
                    self.collection_name,
                )
        return self._hybrid

    @retry(target="qdrant", retry_on=_is_retryable_qdrant_error)
    def upsert_chunks(
        self,
        user_id: uuid.UUID,
        document_id: uuid.UUID,
        filename: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        *,
        timestamp: str | None = None,
    ) -> int:
        """
        Upsert one Qdrant point per chunk. Every point's payload carries
        {user_id, document_id, filename, chunk_index, page_number,
        content, timestamp} — user_id and document_id are what make the
        later retrieval filter (`user_id == current_user.id`) possible
        and mandatory.

        On a hybrid collection each point also gets a sparse vector computed
        from `chunk.content` here, so callers never pass sparse data.

        Points are uploaded in batches of QDRANT_UPSERT_BATCH_SIZE using
        Qdrant's columnar `Batch` form (parallel ids/vectors/payloads
        lists) rather than a list of PointStruct objects, which avoids
        materializing hundreds of intermediate objects for large
        documents and keeps peak memory flat.

        Point ids are deterministic (`point_id_for`), so re-upserting the same
        chunks is idempotent. Callers re-ingesting a document must first call
        `delete_by_document` to drop stale points from a previous, longer run.

        Returns the number of points written.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        if not chunks:
            return 0

        hybrid = self._is_hybrid()
        stored_at = timestamp or _utc_now_iso()
        point_ids = [point_id_for(document_id, chunk.chunk_index) for chunk in chunks]
        payloads = [
            {
                "user_id": str(user_id),
                "document_id": str(document_id),
                "filename": filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "timestamp": stored_at,
            }
            for chunk in chunks
        ]
        sparse = (
            [qmodels.SparseVector(indices=i, values=v) for i, v in (self._sparse.encode_document(c.content) for c in chunks)]
            if hybrid
            else None
        )

        batch_size = max(settings.QDRANT_UPSERT_BATCH_SIZE, 1)
        written = 0
        try:
            with vector_operation_duration_seconds.labels(operation="upsert").time():
                for start in range(0, len(chunks), batch_size):
                    end = min(start + batch_size, len(chunks))
                    vectors = (
                        {DENSE_VECTOR: embeddings[start:end], SPARSE_VECTOR: sparse[start:end]}
                        if sparse is not None
                        else embeddings[start:end]
                    )
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=qmodels.Batch(
                            ids=point_ids[start:end],
                            vectors=vectors,
                            payloads=payloads[start:end],
                        ),
                    )
                    written += end - start
        except Exception:
            vector_operations_total.labels(operation="upsert", outcome="error").inc()
            raise
        vector_operations_total.labels(operation="upsert", outcome="success").inc()
        vector_points_upserted_total.labels(operation="upsert").inc(written)

        logger.debug(
            "Upserted %d vectors for document=%s user=%s",
            written, document_id, user_id,
        )
        return written

    @retry(target="qdrant", retry_on=_is_retryable_qdrant_error)
    def search(
        self,
        query_vector: list[float],
        user_id: uuid.UUID,
        *,
        query_text: str | None = None,
        document_id: uuid.UUID | None = None,
        page_number: int | None = None,
        limit: int = 10,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """
        Similarity search over the caller's own chunks.

        The `user_id` filter is always applied; `document_id` /
        `page_number` are optional narrowing filters. There is no search
        that omits the user_id filter — cross-user retrieval is
        structurally impossible through this method.

        Dense-only (legacy collection, or `query_text` is None/has no
        indexable terms): cosine search, `score_threshold` applies to `score`.

        Hybrid (hybrid collection and `query_text`): one `query_points` call
        with two prefetches — dense (cosine, `score_threshold` applied here
        only, limit max(limit*4, 20)) and sparse (BM25 query, no threshold) —
        fused with RRF to `limit` results. A second call (round trip 2) scores
        the fused ids against the dense vector, so `score` is always the dense
        cosine of that point and `rank_score` is the RRF score that orders the
        list. Points found only by the sparse prefetch can therefore have a
        `score` below `score_threshold`; that is deliberate, so exact-ID
        queries (e.g. "ERR-4021") still return their chunk. Callers that need
        a grounding decision should use `score` for the threshold and
        `rank_score` (when not None) for ordering.
        """
        conditions: list[qmodels.FieldCondition] = [
            qmodels.FieldCondition(
                key="user_id", match=qmodels.MatchValue(value=str(user_id))
            )
        ]
        if document_id is not None:
            conditions.append(
                qmodels.FieldCondition(
                    key="document_id", match=qmodels.MatchValue(value=str(document_id))
                )
            )
        if page_number is not None:
            conditions.append(
                qmodels.FieldCondition(
                    key="page_number", match=qmodels.MatchValue(value=page_number)
                )
            )
        flt = qmodels.Filter(must=conditions)

        hybrid = self._is_hybrid()
        sparse_indices, sparse_values = self._sparse.encode_query(query_text) if query_text and hybrid else ([], [])
        try:
            with vector_operation_duration_seconds.labels(operation="search").time():
                if sparse_indices:
                    results = self._search_hybrid(
                        query_vector, flt, sparse_indices, sparse_values,
                        limit=limit, score_threshold=score_threshold,
                    )
                else:
                    response = self.client.query_points(
                        collection_name=self.collection_name,
                        query=query_vector,
                        using=DENSE_VECTOR if hybrid else None,
                        query_filter=flt,
                        limit=limit,
                        score_threshold=score_threshold,
                        with_payload=True,
                        with_vectors=False,
                    )
                    results = [self._to_search_result(point) for point in response.points]
        except Exception:
            vector_operations_total.labels(operation="search", outcome="error").inc()
            raise
        vector_operations_total.labels(operation="search", outcome="success").inc()
        return results

    def _search_hybrid(
        self,
        query_vector: list[float],
        flt: qmodels.Filter,
        sparse_indices: list[int],
        sparse_values: list[float],
        *,
        limit: int,
        score_threshold: float | None,
    ) -> list[SearchResult]:
        prefetch_limit = max(limit * 4, 20)
        try:
            fused = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    qmodels.Prefetch(
                        query=query_vector, using=DENSE_VECTOR, filter=flt,
                        limit=prefetch_limit, score_threshold=score_threshold,
                    ),
                    qmodels.Prefetch(
                        query=qmodels.SparseVector(indices=sparse_indices, values=sparse_values),
                        using=SPARSE_VECTOR, filter=flt, limit=prefetch_limit,
                    ),
                ],
                query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except KeyError:
            # qdrant-client local mode (":memory:") raises KeyError('sparse') when a sparse
            # query hits a collection that has never stored a sparse point (its IDF store is
            # empty). A server returns no hits. Only an empty collection is tolerated here.
            if self.client.count(collection_name=self.collection_name, exact=True).count == 0:
                return []
            raise
        if not fused.points:
            return []
        ids = [point.id for point in fused.points]
        dense = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR,
            query_filter=qmodels.Filter(must=[flt, qmodels.HasIdCondition(has_id=ids)]),
            limit=len(ids),
            with_payload=False,
            with_vectors=False,
        )
        dense_scores = {str(point.id): float(point.score) for point in dense.points}
        # The dense prefetch only returns points scoring >= score_threshold, so any point
        # below it was matched by the sparse leg alone. Such a point is kept only when its
        # dense score clears HYBRID_SPARSE_ONLY_MIN_DENSE_SCORE. With no threshold the caller
        # asked for everything, so nothing is dropped.
        floor = score_threshold
        if score_threshold is not None:
            floor = min(score_threshold, settings.HYBRID_SPARSE_ONLY_MIN_DENSE_SCORE)
        return [
            self._to_search_result(
                point,
                score=dense_scores.get(str(point.id), 0.0),
                rank_score=float(point.score),
            )
            for point in fused.points
            if floor is None or dense_scores.get(str(point.id), 0.0) >= floor
        ]

    @retry(target="qdrant", retry_on=_is_retryable_qdrant_error)
    def delete_by_document(self, document_id: uuid.UUID, user_id: uuid.UUID) -> None:
        """
        Delete every vector belonging to a document. Filtered by BOTH
        document_id and user_id so that even a caller who somehow got
        hold of another user's document_id cannot delete those vectors
        without also matching that user's own user_id.
        """
        try:
            with vector_operation_duration_seconds.labels(operation="delete").time():
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=qmodels.FilterSelector(
                        filter=qmodels.Filter(
                            must=[
                                qmodels.FieldCondition(
                                    key="document_id", match=qmodels.MatchValue(value=str(document_id))
                                ),
                                qmodels.FieldCondition(
                                    key="user_id", match=qmodels.MatchValue(value=str(user_id))
                                ),
                            ]
                        )
                    ),
                )
        except Exception:
            vector_operations_total.labels(operation="delete", outcome="error").inc()
            raise
        vector_operations_total.labels(operation="delete", outcome="success").inc()
        logger.debug(
            "Deleted vectors for document=%s user=%s", document_id, user_id
        )

    @retry(target="qdrant", retry_on=_is_retryable_qdrant_error)
    def count_by_document(self, document_id: uuid.UUID, user_id: uuid.UUID) -> int:
        """Number of stored chunks for a document (scoped by user)."""
        try:
            with vector_operation_duration_seconds.labels(operation="count").time():
                result = self.client.count(
                    collection_name=self.collection_name,
                    count_filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="document_id", match=qmodels.MatchValue(value=str(document_id))
                            ),
                            qmodels.FieldCondition(
                                key="user_id", match=qmodels.MatchValue(value=str(user_id))
                            ),
                        ]
                    ),
                )
        except Exception:
            vector_operations_total.labels(operation="count", outcome="error").inc()
            raise
        vector_operations_total.labels(operation="count", outcome="success").inc()
        return result.count

    @staticmethod
    def _to_search_result(
        point, *, score: float | None = None, rank_score: float | None = None
    ) -> SearchResult:
        payload = point.payload or {}
        return SearchResult(
            point_id=str(point.id),
            score=float(point.score) if score is None else score,
            user_id=str(payload.get("user_id", "")),
            document_id=str(payload.get("document_id", "")),
            filename=payload.get("filename", ""),
            page_number=payload.get("page_number"),
            chunk_index=int(payload.get("chunk_index", -1)),
            content=payload.get("content", ""),
            timestamp=payload.get("timestamp"),
            rank_score=rank_score,
        )
