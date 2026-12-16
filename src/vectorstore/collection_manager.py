"""
Qdrant collection lifecycle management.

Responsible for making sure the configured collection exists with the
right vector configuration, and that every payload field that filters
searches/deletes has a payload index. The `user_id` index in particular
is the multi-tenant isolation mechanism — every Qdrant query must filter
on `user_id`, and it is created as a tenant index (`is_tenant=True`) so
Qdrant can lay out per-tenant HNSW sub-graphs (see QDRANT_TENANT_OPTIMIZED).

`QDRANT_COLLECTION_NAME` is the logical name the app uses. It may be a
concrete collection or an alias; `ensure_collection` resolves either.

Settings applied at collection *creation* only (existing collections are
never mutated): QDRANT_TENANT_OPTIMIZED (HNSW payload_m=16, m=0) and
QDRANT_QUANTIZATION (INT8 scalar quantization), plus on_disk_payload=True.

Zero-downtime reindex (e.g. EMBEDDING_DIMENSION or model change):
  1. `new = create_versioned_collection(client, "v2")` -> "<base>_v2".
  2. Backfill `new` with re-embedded points, writing to the concrete name.
  3. `swap_alias(client, settings.QDRANT_COLLECTION_NAME, new)` — one atomic
     Qdrant request; the app reads/writes through the alias with no restart.
     swap_alias refuses a target whose dimension/distance does not match.
  4. Keep the old collection for rollback; delete it once verified.
  Qdrant cannot create an alias whose name is an existing concrete collection.
  If QDRANT_COLLECTION_NAME is still concrete, migrate it once: backfill into a
  versioned collection, stop writes, delete the concrete collection, then
  swap_alias under the old name.
"""
import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.core.config import settings

logger = logging.getLogger("second_brain.vectorstore")


class CollectionMismatchError(RuntimeError):
    """Existing Qdrant collection is incompatible with the current embedding config."""


# Payload fields that carry filtering metadata, and the index schema each
# requires. `content` and `timestamp` are stored in every payload but not
# indexed — there is no exact-match/range query on them today, and
# indexing large text fields wastes memory for no benefit.
INDEXED_PAYLOAD_FIELDS: dict[str, qmodels.PayloadSchemaType | qmodels.KeywordIndexParams] = {
    "user_id": qmodels.KeywordIndexParams(type="keyword", is_tenant=True),
    "document_id": qmodels.PayloadSchemaType.KEYWORD,
    "filename": qmodels.PayloadSchemaType.KEYWORD,
    "page_number": qmodels.PayloadSchemaType.INTEGER,
    "chunk_index": qmodels.PayloadSchemaType.INTEGER,
}


DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"


def is_hybrid_collection(info: qmodels.CollectionInfo) -> bool:
    """True for the named dense+sparse layout; False for a legacy single unnamed vector."""
    params = info.config.params
    return isinstance(params.vectors, dict) and DENSE_VECTOR in params.vectors and SPARSE_VECTOR in (params.sparse_vectors or {})


def ensure_collection(client: QdrantClient, *, hybrid: bool | None = None) -> None:
    """
    Idempotently ensures the logical collection exists with the correct
    vector size/distance, and that payload indexes exist for every indexed
    field. Safe to call on every app startup. `hybrid` only controls the
    layout of a collection created here (default HYBRID_SEARCH_ENABLED); an
    existing legacy collection is accepted as-is. Raises CollectionMismatchError
    if an existing collection has a different dimension or distance.
    """
    name = settings.QDRANT_COLLECTION_NAME
    target = _resolve(client, name)
    if target is None:
        logger.info("Creating Qdrant collection '%s'", name)
        _create_collection(client, name, hybrid=settings.HYBRID_SEARCH_ENABLED if hybrid is None else hybrid)
        target = name
    else:
        _check_vectors(client.get_collection(target), target)

    for field_name, schema in INDEXED_PAYLOAD_FIELDS.items():
        _ensure_payload_index(client, target, field_name, schema)


def create_versioned_collection(
    client: QdrantClient, version: str, *, hybrid: bool | None = None, exist_ok: bool = False
) -> str:
    """
    Create `<QDRANT_COLLECTION_NAME>_<version>` with the current config; return its name.
    With exist_ok=True an existing collection of that name is reused (validated), so a
    re-run of a reindex is idempotent.
    """
    name = f"{settings.QDRANT_COLLECTION_NAME}_{version}"
    if _resolve(client, name) is not None:
        if not exist_ok:
            raise ValueError(f"Qdrant collection '{name}' already exists")
        _check_vectors(client.get_collection(name), name)
        for field_name, schema in INDEXED_PAYLOAD_FIELDS.items():
            _ensure_payload_index(client, name, field_name, schema)
        return name
    _create_collection(client, name, hybrid=settings.HYBRID_SEARCH_ENABLED if hybrid is None else hybrid)
    for field_name, schema in INDEXED_PAYLOAD_FIELDS.items():
        _ensure_payload_index(client, name, field_name, schema)
    return name


def swap_alias(client: QdrantClient, alias: str, target: str) -> None:
    """Atomically point `alias` at `target` (validated against EMBEDDING_DIMENSION first)."""
    _check_vectors(client.get_collection(target), target)
    ops: list[qmodels.AliasOperations] = []
    if any(a.alias_name == alias for a in client.get_aliases().aliases):
        ops.append(qmodels.DeleteAliasOperation(delete_alias=qmodels.DeleteAlias(alias_name=alias)))
    ops.append(
        qmodels.CreateAliasOperation(
            create_alias=qmodels.CreateAlias(collection_name=target, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=ops)
    logger.info("Alias '%s' now points to '%s'", alias, target)


def collection_status(client: QdrantClient) -> dict[str, int | str]:
    """Cheap readiness snapshot of the logical collection: name, dimension, points."""
    name = _resolve(client, settings.QDRANT_COLLECTION_NAME)
    if name is None:
        raise RuntimeError(f"Qdrant collection '{settings.QDRANT_COLLECTION_NAME}' does not exist")
    info = client.get_collection(name)
    return {
        "collection": name,
        "dimension": _check_vectors(info, name).size,
        "points": info.points_count or 0,
    }


def _resolve(client: QdrantClient, name: str) -> str | None:
    """Return the concrete collection behind `name` (an alias or a collection), or None."""
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    if name in aliases:
        return aliases[name]
    existing = {c.name for c in client.get_collections().collections}
    return name if name in existing else None


def _create_collection(client: QdrantClient, name: str, *, hybrid: bool) -> None:
    """Hybrid: named "dense" (cosine) + "sparse" (IDF-modified). Legacy: one unnamed cosine vector."""
    dense = qmodels.VectorParams(size=settings.EMBEDDING_DIMENSION, distance=qmodels.Distance.COSINE)
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE_VECTOR: dense} if hybrid else dense,
        sparse_vectors_config=(
            {
                SPARSE_VECTOR: qmodels.SparseVectorParams(
                    modifier=qmodels.Modifier.IDF,
                    index=qmodels.SparseIndexParams(on_disk=False),
                )
            }
            if hybrid
            else None
        ),
        on_disk_payload=True,
        hnsw_config=qmodels.HnswConfigDiff(payload_m=16, m=0) if settings.QDRANT_TENANT_OPTIMIZED else None,
        quantization_config=(
            qmodels.ScalarQuantization(
                scalar=qmodels.ScalarQuantizationConfig(
                    type=qmodels.ScalarType.INT8, quantile=0.99, always_ram=True
                )
            )
            if settings.QDRANT_QUANTIZATION
            else None
        ),
    )


def _check_vectors(info: qmodels.CollectionInfo, name: str) -> qmodels.VectorParams:
    """Validate the dense vector (legacy or hybrid layout); returns its VectorParams."""
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        if not is_hybrid_collection(info):
            raise CollectionMismatchError(f"collection {name} has named vectors without a dense+sparse layout")
        vectors = vectors[DENSE_VECTOR]
    if not isinstance(vectors, qmodels.VectorParams):
        raise CollectionMismatchError(f"collection {name} has an unsupported vector layout")
    if vectors.size != settings.EMBEDDING_DIMENSION:
        raise CollectionMismatchError(
            f"collection {name} has dim {vectors.size}, EMBEDDING_DIMENSION is "
            f"{settings.EMBEDDING_DIMENSION} — reindex required"
        )
    if vectors.distance != qmodels.Distance.COSINE:
        raise CollectionMismatchError(
            f"collection {name} uses distance {vectors.distance}, expected COSINE — reindex required"
        )
    return vectors


def _ensure_payload_index(
    client: QdrantClient,
    collection_name: str,
    field_name: str,
    schema: qmodels.PayloadSchemaType | qmodels.KeywordIndexParams,
) -> None:
    """
    Create a payload index, tolerating a pre-existing index on the same
    field. Qdrant no-ops an identical index; if a conflicting index type
    already exists (e.g. a dev collection built before a schema change),
    log and continue rather than failing app startup.
    """
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=schema,
        )
    except Exception as exc:  # noqa: BLE001 - collection provisioning must not brick startup
        logger.warning(
            "Payload index '%s' could not be created on '%s': %s",
            field_name, collection_name, exc,
        )
