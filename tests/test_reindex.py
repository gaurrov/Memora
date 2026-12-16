"""
Tests for the offline reindex CLI (src/vectorstore/reindex.py).

Runs the real reindex pipeline against in-process Qdrant, a SQLite session
(conftest `db_session`), real .txt files on disk and a deterministic fake
embedder. Covers the hybrid target layout, per-user isolation, idempotent
re-runs, per-document failure reporting, and the alias swap guards.
"""
import hashlib
import uuid
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.core.config import settings
from src.core.constants import FileType, ProcessingStatus
from src.models.document_model import Document
from src.models.user_model import User
from src.repositories.vector_repository import VectorRepository
from src.vectorstore import reindex as reindex_module
from src.vectorstore.collection_manager import is_hybrid_collection

DIM = settings.EMBEDDING_DIMENSION


class FakeEmbedder:
    """Deterministic unit vectors keyed by text; counts calls to exercise batching."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            seed = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")
            vector = np.random.default_rng(seed).normal(size=DIM)
            out.append((vector / np.linalg.norm(vector)).tolist())
        return out


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setattr(reindex_module.settings, "QDRANT_COLLECTION_NAME", "kb_reindex")
    return reindex_module.settings


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def _add_document(session, tmp_path: Path, user_id: uuid.UUID, name: str, text: str,
                   status: ProcessingStatus = ProcessingStatus.COMPLETED) -> Document:
    path = tmp_path / f"{uuid.uuid4()}_{name}"
    path.write_text(text, encoding="utf-8")
    if session.get(User, user_id) is None:  # FK owner (Postgres enforces it; SQLite doesn't)
        session.add(User(id=user_id, username=f"u_{user_id.hex[:12]}", email=f"{user_id.hex}@example.com",
                         hashed_password="not-a-real-hash"))
    document = Document(
        user_id=user_id,
        filename=name,
        file_type=FileType.TXT,
        file_path=str(path),
        file_size_bytes=len(text),
        processing_status=status,
        chunk_count=0,
    )
    session.add(document)
    session.commit()
    return document


def _count(client: QdrantClient, collection: str) -> int:
    return client.count(collection_name=collection, exact=True).count


class TestReindex:
    def test_builds_hybrid_collection_with_every_completed_document(self, db_session, client, tmp_path, cfg):
        alice, bob = uuid.uuid4(), uuid.uuid4()
        _add_document(db_session, tmp_path, alice, "alice.txt", "ERR-4021 means the KMS key expired.")
        _add_document(db_session, tmp_path, bob, "bob.txt", "Escalate LX-88213 to on-call.")
        _add_document(db_session, tmp_path, bob, "pending.txt", "not indexed", ProcessingStatus.PENDING)

        report = reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", batch=1)

        assert report.collection == "kb_reindex_v2"
        assert (report.total, report.succeeded, report.failed) == (2, 2, [])
        assert is_hybrid_collection(client.get_collection("kb_reindex_v2"))
        assert report.points == _count(client, "kb_reindex_v2") == 2

    def test_search_is_scoped_to_each_user_in_new_collection(self, db_session, client, tmp_path, cfg):
        alice, bob = uuid.uuid4(), uuid.uuid4()
        _add_document(db_session, tmp_path, alice, "alice.txt", "ERR-4021 means the KMS key expired.")
        _add_document(db_session, tmp_path, bob, "bob.txt", "ERR-4021 is unrelated for bob.")
        reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2")

        repo = VectorRepository(client, collection_name="kb_reindex_v2")
        results = repo.search(FakeEmbedder().embed_documents(["ERR-4021"])[0], alice, query_text="ERR-4021")

        assert results and all(r.user_id == str(alice) for r in results)

    def test_rerun_is_idempotent(self, db_session, client, tmp_path, cfg):
        user = uuid.uuid4()
        _add_document(db_session, tmp_path, user, "notes.txt", "alpha beta gamma. " * 80)
        first = reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", batch=2)
        before = _count(client, "kb_reindex_v2")

        second = reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", batch=3)

        assert first.points == second.points
        assert _count(client, "kb_reindex_v2") == before

    def test_missing_file_is_reported_and_run_continues(self, db_session, client, tmp_path, cfg):
        user = uuid.uuid4()
        broken = _add_document(db_session, tmp_path, user, "gone.txt", "text")
        Path(broken.file_path).unlink()
        _add_document(db_session, tmp_path, user, "ok.txt", "ERR-4021 fine.")

        report = reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2")

        assert report.succeeded == 1
        assert [doc_id for doc_id, _ in report.failed] == [str(broken.id)]

    def test_swap_points_alias_at_new_collection(self, db_session, client, tmp_path, cfg):
        _add_document(db_session, tmp_path, uuid.uuid4(), "ok.txt", "ERR-4021 fine.")

        reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", swap=True)

        aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
        assert aliases == {"kb_reindex": "kb_reindex_v2"}

    def test_swap_is_skipped_when_a_document_fails(self, db_session, client, tmp_path, cfg):
        user = uuid.uuid4()
        broken = _add_document(db_session, tmp_path, user, "gone.txt", "text")
        Path(broken.file_path).unlink()

        report = reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", swap=True)

        assert report.failed and client.get_aliases().aliases == []

    def test_swap_refused_when_logical_name_is_a_concrete_collection(self, db_session, client, cfg):
        from qdrant_client.http import models as qmodels

        client.create_collection("kb_reindex", vectors_config=qmodels.VectorParams(size=DIM, distance=qmodels.Distance.COSINE))

        with pytest.raises(RuntimeError, match="concrete collection"):
            reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", swap=True)

    def test_batch_controls_embedding_calls(self, db_session, client, tmp_path, cfg):
        user = uuid.uuid4()
        _add_document(db_session, tmp_path, user, "long.txt", "alpha beta gamma delta. " * 300)
        embedder = FakeEmbedder()

        reindex_module.reindex(db_session, client, embedder, version="v2", batch=1)

        assert embedder.calls > 1

    def test_rejects_non_positive_batch(self, db_session, client, cfg):
        with pytest.raises(ValueError, match="batch"):
            reindex_module.reindex(db_session, client, FakeEmbedder(), version="v2", batch=0)
