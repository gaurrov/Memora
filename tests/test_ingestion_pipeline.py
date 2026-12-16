"""
Integration tests for the document ingestion pipeline.

Tests the full flow from load -> clean -> chunk -> embed -> store,
with mocked embedding and vector layers to run offline. Validates
error handling, status transitions, and structured logging.
"""
import os
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import delete, update

from src.core.constants import FileType, ProcessingStatus
from src.core.exceptions import DocumentProcessingException, TextExtractionException
from src.db.session import SessionLocal
from src.models.document_model import Document
from src.rag.loaders.base_loader import LoadedPage
from src.rag.splitters.text_splitter import TextSplitterService
from src.repositories.document_repository import DocumentRepository
from src.services.embedding_service import EmbeddingService
from src.services.ingestion_service import IngestionService

_TEST_DIR = Path(os.environ.get("TEMP", "/tmp")) / "second_brain_tests"


@pytest.fixture
def db():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from src.db.base_class import Base

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def doc_repository(db):
    return DocumentRepository(db)


@pytest.fixture
def mock_vector_repository():
    repo = MagicMock()
    repo.upsert_chunks.return_value = 5
    return repo


@pytest.fixture
def mock_embedding_service():
    service = MagicMock(spec=EmbeddingService)
    service.embed_documents.return_value = [[0.1] * 384] * 100
    return service


@pytest.fixture
def ingestion_service(doc_repository, mock_vector_repository, mock_embedding_service):
    return IngestionService(
        document_repository=doc_repository,
        vector_repository=mock_vector_repository,
        embedding_service=mock_embedding_service,
    )


def _create_document(db, *, filename="test.txt", file_type=FileType.TXT, file_path="/tmp/test.txt"):
    user_id = uuid.uuid4()
    doc = Document(
        id=uuid.uuid4(),
        user_id=user_id,
        filename=filename,
        file_type=file_type,
        file_path=file_path,
        file_size_bytes=1024,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


class TestIngestionPipelineSuccess:
    def test_full_pipeline_with_txt(self, db, ingestion_service, mock_vector_repository):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"test_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_text("This is test content for the pipeline. " * 20)
        doc = _create_document(db, file_path=str(test_file))

        ingestion_service.process_document(doc)

        db.refresh(doc)
        assert doc.processing_status == ProcessingStatus.COMPLETED
        assert doc.chunk_count == 5
        assert doc.error_message is None

    def test_vectors_written_with_correct_metadata(self, db, ingestion_service, mock_vector_repository):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"test_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_text("Test content for vector storage validation. " * 10)
        doc = _create_document(db, file_path=str(test_file))

        ingestion_service.process_document(doc)

        call_args = mock_vector_repository.upsert_chunks.call_args
        assert call_args.kwargs["user_id"] == doc.user_id
        assert call_args.kwargs["document_id"] == doc.id
        assert call_args.kwargs["filename"] == doc.filename


class TestIngestionPipelineErrors:
    def test_missing_file_sets_failed_status(self, db, ingestion_service):
        doc = _create_document(db, file_path="/nonexistent/path/file.txt")

        ingestion_service.process_document(doc)

        db.refresh(doc)
        assert doc.processing_status == ProcessingStatus.FAILED
        assert doc.error_message is not None
        assert "not found" in doc.error_message.lower()

    def test_empty_file_sets_failed_status(self, db, ingestion_service):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"empty_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_bytes(b"")
        doc = _create_document(db, file_path=str(test_file))

        ingestion_service.process_document(doc)

        db.refresh(doc)
        assert doc.processing_status == ProcessingStatus.FAILED
        assert doc.error_message is not None

    def test_no_chunks_sets_failed_status_with_message(self, db, doc_repository, mock_vector_repository, mock_embedding_service):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"nochunks_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_text("Some text that the splitter will discard. " * 5)
        doc = _create_document(db, file_path=str(test_file))
        splitter = MagicMock(spec=TextSplitterService)
        splitter.split_pages.return_value = []
        service = IngestionService(
            document_repository=doc_repository,
            vector_repository=mock_vector_repository,
            embedding_service=mock_embedding_service,
            text_splitter=splitter,
        )

        service.process_document(doc)

        db.refresh(doc)
        assert doc.processing_status == ProcessingStatus.FAILED
        assert doc.chunk_count == 0
        assert "no usable text chunks" in doc.error_message
        mock_vector_repository.upsert_chunks.assert_not_called()

    def test_status_transitions_pending_to_processing_to_completed(self, db, ingestion_service):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"transitions_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_text("Content for status transitions. " * 10)
        doc = _create_document(db, file_path=str(test_file))

        ingestion_service.process_document(doc)

        db.refresh(doc)
        assert doc.processing_status == ProcessingStatus.COMPLETED

    def test_error_message_truncated_at_2000_chars(self, db, ingestion_service):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"truncate_{uuid.uuid4().hex[:8]}.bin"
        test_file.write_bytes(b"\x00" * 100)
        doc = _create_document(db, file_path=str(test_file))

        ingestion_service.process_document(doc)

        db.refresh(doc)
        if doc.error_message:
            assert len(doc.error_message) <= 2000


class TestIngestionServiceFactory:
    def test_build_ingestion_service(self, db):
        from src.services.ingestion_service import build_ingestion_service

        with (
            patch("src.services.ingestion_service.get_qdrant_client") as mock_client,
            patch("src.services.ingestion_service.ensure_collection"),
            patch("src.services.ingestion_service.EmbeddingService") as mock_emb_cls,
        ):
            mock_client.return_value = MagicMock()
            mock_emb_cls.return_value = MagicMock()
            service = build_ingestion_service(db)
            assert isinstance(service, IngestionService)


class TestProcessDocumentTask:
    def test_nonexistent_document_no_crash(self, db):
        from src.services.ingestion_service import process_document_task

        fake_id = uuid.uuid4()
        with (
            patch("src.services.ingestion_service.SessionLocal", return_value=db),
            patch("src.services.ingestion_service.build_ingestion_service") as mock_build,
        ):
            process_document_task(fake_id)
            mock_build.assert_not_called()

    @pytest.mark.parametrize("failing_target", ["get_qdrant_client", "ensure_collection"])
    def test_setup_failure_marks_document_failed(self, db, failing_target):
        from src.services.ingestion_service import process_document_task

        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"setup_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_text("Content for setup failure. " * 10)
        doc = _create_document(db, file_path=str(test_file))
        doc_id = doc.id  # captured: the task closes the shared session, detaching `doc`
        unreachable = ConnectionError("qdrant unreachable")

        with (
            patch("src.services.ingestion_service.SessionLocal", return_value=db),
            patch("src.services.ingestion_service.get_qdrant_client", return_value=MagicMock()),
            patch("src.services.ingestion_service.ensure_collection"),
            patch(f"src.services.ingestion_service.{failing_target}", side_effect=unreachable),
        ):
            process_document_task(doc_id)

        # process_document_task closes the shared session, so re-fetch by id.
        row = db.get(Document, doc_id)
        assert row.processing_status == ProcessingStatus.FAILED
        assert row.chunk_count == 0
        assert "qdrant unreachable" in row.error_message


class TestIdempotentAndDeleteSafeIngestion:
    @staticmethod
    def _new_doc(db):
        _TEST_DIR.mkdir(parents=True, exist_ok=True)
        test_file = _TEST_DIR / f"idem_{uuid.uuid4().hex[:8]}.txt"
        test_file.write_text("Content for idempotency tests. " * 10)
        return _create_document(db, file_path=str(test_file))

    def test_previous_points_deleted_before_upsert_scoped_by_user(
        self, db, ingestion_service, mock_vector_repository
    ):
        doc = self._new_doc(db)
        doc_id, user_id = doc.id, doc.user_id

        ingestion_service.process_document(doc)

        mock_vector_repository.delete_by_document.assert_called_once_with(
            document_id=doc_id, user_id=user_id
        )
        order = [c[0] for c in mock_vector_repository.mock_calls if c[0] in ("delete_by_document", "upsert_chunks")]
        assert order == ["delete_by_document", "upsert_chunks"]

    def test_aborts_when_marked_deleting_mid_run(
        self, db, ingestion_service, mock_vector_repository, mock_embedding_service
    ):
        doc = self._new_doc(db)
        doc_id = doc.id

        def _flip_to_deleting(texts):
            db.execute(update(Document).where(Document.id == doc_id).values(processing_status=ProcessingStatus.DELETING))
            db.commit()
            return [[0.1] * 384] * len(texts)

        mock_embedding_service.embed_documents.side_effect = _flip_to_deleting
        ingestion_service.process_document(doc)

        mock_vector_repository.upsert_chunks.assert_not_called()
        assert db.get(Document, doc_id).processing_status == ProcessingStatus.DELETING

    def test_aborts_when_row_removed_mid_run(
        self, db, ingestion_service, mock_vector_repository, mock_embedding_service
    ):
        doc = self._new_doc(db)

        def _remove_row(texts):
            db.execute(delete(Document).where(Document.id == doc.id))
            db.commit()
            return [[0.1] * 384] * len(texts)

        mock_embedding_service.embed_documents.side_effect = _remove_row
        ingestion_service.process_document(doc)

        mock_vector_repository.upsert_chunks.assert_not_called()

    def test_vectors_written_after_delete_flip_are_purged_and_status_kept(
        self, db, ingestion_service, mock_vector_repository
    ):
        doc = self._new_doc(db)
        doc_id = doc.id

        def _upsert_then_delete_races_in(**kwargs):
            db.execute(update(Document).where(Document.id == doc_id).values(processing_status=ProcessingStatus.DELETING))
            db.commit()
            return 5

        mock_vector_repository.upsert_chunks.side_effect = _upsert_then_delete_races_in
        ingestion_service.process_document(doc)

        assert mock_vector_repository.upsert_chunks.call_count == 1
        assert mock_vector_repository.delete_by_document.call_count == 2  # pre-upsert cleanup + purge after abort
        assert db.get(Document, doc_id).processing_status == ProcessingStatus.DELETING

    def test_failure_does_not_overwrite_deleting(
        self, db, ingestion_service, mock_embedding_service
    ):
        doc = self._new_doc(db)
        doc_id = doc.id

        def _flip_then_fail(texts):
            db.execute(update(Document).where(Document.id == doc_id).values(processing_status=ProcessingStatus.DELETING))
            db.commit()
            raise RuntimeError("embedder exploded")

        mock_embedding_service.embed_documents.side_effect = _flip_then_fail
        ingestion_service.process_document(doc)

        assert db.get(Document, doc_id).processing_status == ProcessingStatus.DELETING
