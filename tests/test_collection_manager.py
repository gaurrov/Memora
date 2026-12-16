"""
Unit tests for Qdrant collection provisioning (src/vectorstore/collection_manager.py).

Uses in-process ``QdrantClient(":memory:")`` for lifecycle, dimension and alias
behaviour. Local mode ignores payload indexes, HNSW and quantization, so those
settings are asserted on the ``create_collection`` / ``create_payload_index``
kwargs with a mocked client.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.vectorstore import collection_manager as cm
from src.vectorstore.collection_manager import CollectionMismatchError


_real_ensure_collection = cm.ensure_collection


@pytest.fixture(autouse=True)
def _restore_real_ensure_collection(monkeypatch):
    # tests/conftest.py stubs ensure_collection for every test; these tests exercise the real one.
    monkeypatch.setattr(cm, "ensure_collection", _real_ensure_collection)


@pytest.fixture
def client():
    return QdrantClient(":memory:")


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setattr(cm.settings, "QDRANT_COLLECTION_NAME", "kb_test")
    monkeypatch.setattr(cm.settings, "EMBEDDING_DIMENSION", 768)
    monkeypatch.setattr(cm.settings, "QDRANT_TENANT_OPTIMIZED", True)
    monkeypatch.setattr(cm.settings, "QDRANT_QUANTIZATION", True)
    return cm.settings


def _mock_client(collections=(), aliases=()):
    client = MagicMock(spec=QdrantClient)
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=n) for n in collections]
    )
    client.get_aliases.return_value = SimpleNamespace(
        aliases=[SimpleNamespace(alias_name=a, collection_name=c) for a, c in aliases]
    )
    return client


class TestCreateParams:
    def test_new_collection_created_with_tenant_and_quantization_params(self, cfg):
        client = _mock_client()

        cm.ensure_collection(client)

        kwargs = client.create_collection.call_args.kwargs
        assert kwargs["collection_name"] == "kb_test"
        assert kwargs["vectors_config"]["dense"].size == 768
        assert kwargs["vectors_config"]["dense"].distance == qmodels.Distance.COSINE
        assert kwargs["sparse_vectors_config"]["sparse"].modifier == qmodels.Modifier.IDF
        assert kwargs["on_disk_payload"] is True
        assert kwargs["hnsw_config"].payload_m == 16
        assert kwargs["hnsw_config"].m == 0
        quant = kwargs["quantization_config"].scalar
        assert quant.type == qmodels.ScalarType.INT8
        assert quant.quantile == 0.99
        assert quant.always_ram is True

    def test_tenant_and_quantization_flags_disable_params(self, cfg, monkeypatch):
        monkeypatch.setattr(cm.settings, "QDRANT_TENANT_OPTIMIZED", False)
        monkeypatch.setattr(cm.settings, "QDRANT_QUANTIZATION", False)
        client = _mock_client()

        cm.ensure_collection(client)

        kwargs = client.create_collection.call_args.kwargs
        assert kwargs["hnsw_config"] is None
        assert kwargs["quantization_config"] is None

    def test_user_id_index_is_tenant_and_others_plain_keyword(self, cfg):
        client = _mock_client()

        cm.ensure_collection(client)

        indexes = {
            c.kwargs["field_name"]: c.kwargs["field_schema"]
            for c in client.create_payload_index.call_args_list
        }
        assert set(indexes) == set(cm.INDEXED_PAYLOAD_FIELDS)
        user_schema = indexes["user_id"]
        assert isinstance(user_schema, qmodels.KeywordIndexParams)
        assert user_schema.is_tenant is True
        assert indexes["document_id"] == qmodels.PayloadSchemaType.KEYWORD
        assert indexes["chunk_index"] == qmodels.PayloadSchemaType.INTEGER

    def test_existing_collection_is_not_recreated(self, cfg):
        client = _mock_client(collections=["kb_test"], aliases=[])
        client.get_collection.return_value = _info(768)

        cm.ensure_collection(client)

        client.create_collection.assert_not_called()


class TestLocalLifecycle:
    def test_second_call_is_idempotent(self, cfg, client):
        cm.ensure_collection(client)
        cm.ensure_collection(client)

        names = [c.name for c in client.get_collections().collections]
        assert names == ["kb_test"]
        assert cm.collection_status(client)["dimension"] == 768

    def test_dimension_mismatch_raises_with_reindex_message(self, cfg, client, monkeypatch):
        cm.ensure_collection(client)
        monkeypatch.setattr(cm.settings, "EMBEDDING_DIMENSION", 1024)

        with pytest.raises(CollectionMismatchError, match="has dim 768, EMBEDDING_DIMENSION is 1024"):
            cm.ensure_collection(client)

    def test_distance_mismatch_raises(self, cfg):
        client = _mock_client(collections=["kb_test"])
        client.get_collection.return_value = _info(768, distance=qmodels.Distance.DOT)

        with pytest.raises(CollectionMismatchError, match="expected COSINE"):
            cm.ensure_collection(client)

    def test_versioned_collection_and_alias_resolution(self, cfg, client):
        cm.ensure_collection(client)
        new = cm.create_versioned_collection(client, "v2")
        assert new == "kb_test_v2"

        cm.swap_alias(client, "kb_test", new)

        assert cm._resolve(client, "kb_test") == "kb_test_v2"
        status = cm.collection_status(client)
        assert status["collection"] == "kb_test_v2"
        assert status["dimension"] == 768

    def test_ensure_collection_works_when_name_is_alias(self, cfg, client):
        cm.ensure_collection(client)
        cm.swap_alias(client, "kb_test", cm.create_versioned_collection(client, "v2"))
        created_before = len(client.get_collections().collections)

        cm.ensure_collection(client)

        assert len(client.get_collections().collections) == created_before

    def test_swap_alias_repoints_existing_alias(self, cfg, client):
        cm.ensure_collection(client)
        v2 = cm.create_versioned_collection(client, "v2")
        v3 = cm.create_versioned_collection(client, "v3")
        cm.swap_alias(client, "kb_test", v2)

        cm.swap_alias(client, "kb_test", v3)

        assert cm._resolve(client, "kb_test") == v3

    def test_swap_alias_rejects_wrong_dimension_target(self, cfg, client):
        cm.ensure_collection(client)
        client.create_collection(
            collection_name="kb_wide",
            vectors_config=qmodels.VectorParams(size=1024, distance=qmodels.Distance.COSINE),
        )

        with pytest.raises(CollectionMismatchError, match="has dim 1024"):
            cm.swap_alias(client, "kb_test", "kb_wide")
        assert cm._resolve(client, "kb_test") == "kb_test"

    def test_create_versioned_collection_refuses_existing_name(self, cfg, client):
        cm.create_versioned_collection(client, "v2")
        with pytest.raises(ValueError, match="already exists"):
            cm.create_versioned_collection(client, "v2")


def _info(size, distance=qmodels.Distance.COSINE):
    return SimpleNamespace(
        points_count=0,
        config=SimpleNamespace(
            params=SimpleNamespace(vectors=qmodels.VectorParams(size=size, distance=distance))
        ),
    )


class TestLegacyAndHybridLayouts:
    def test_legacy_layout_creates_single_unnamed_vector(self, cfg):
        client = _mock_client()

        cm.ensure_collection(client, hybrid=False)

        kwargs = client.create_collection.call_args.kwargs
        assert isinstance(kwargs["vectors_config"], qmodels.VectorParams)
        assert kwargs["sparse_vectors_config"] is None

    def test_existing_legacy_collection_passes_validation(self, cfg):
        legacy = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(
            vectors=qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE), sparse_vectors=None)))
        client = _mock_client(collections=["kb_test"])
        client.get_collection.return_value = legacy

        cm.ensure_collection(client)

        client.create_collection.assert_not_called()

    def test_hybrid_dimension_mismatch_is_rejected(self, cfg):
        hybrid = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(
            vectors={"dense": qmodels.VectorParams(size=384, distance=qmodels.Distance.COSINE)},
            sparse_vectors={"sparse": qmodels.SparseVectorParams()})))
        client = _mock_client(collections=["kb_test"])
        client.get_collection.return_value = hybrid

        with pytest.raises(CollectionMismatchError, match="dim 384"):
            cm.ensure_collection(client)

    def test_named_vectors_without_sparse_are_rejected(self, cfg):
        dense_only_named = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(
            vectors={"dense": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE)},
            sparse_vectors=None)))
        client = _mock_client(collections=["kb_test"])
        client.get_collection.return_value = dense_only_named

        with pytest.raises(CollectionMismatchError, match="without a dense\\+sparse layout"):
            cm.ensure_collection(client)

    def test_create_versioned_collection_reuses_existing_with_exist_ok(self, cfg):
        client = _mock_client(collections=["kb_test_v2"])
        client.get_collection.return_value = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(
            vectors={"dense": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE)},
            sparse_vectors={"sparse": qmodels.SparseVectorParams()})))

        assert cm.create_versioned_collection(client, "v2", exist_ok=True) == "kb_test_v2"
        client.create_collection.assert_not_called()
        with pytest.raises(ValueError, match="already exists"):
            cm.create_versioned_collection(client, "v2")
