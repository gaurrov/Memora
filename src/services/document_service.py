"""
Document service — the use-case layer for document management.

Handles the upload flow (validate -> store file -> dedupe -> create DB row
with status PENDING). Processing (extract/chunk/embed/store vectors) is
dispatched via a `dispatch_processing` callable injected at construction
time — this keeps the service decoupled from FastAPI's BackgroundTasks
and makes swapping to Celery/RQ a one-line change. Every method that
touches an existing document requires `user_id` and delegates to
`DocumentRepository.get_by_id_for_user`, so ownership is enforced before
any read, status check, or delete can proceed.
"""
import hashlib
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy.orm import Session

from src.core.constants import ProcessingStatus
from src.core.exceptions import (
    DocumentDeletionFailedException,
    DocumentNotFoundException,
    DuplicateDocumentException,
)
from src.models.document_model import Document
from src.repositories.document_repository import DocumentRepository
from src.repositories.vector_repository import VectorRepository
from src.utils.file_utils import build_storage_path, delete_document_directory, save_upload_file, validate_file_type, validate_magic_bytes
from src.vectorstore.qdrant_client import get_qdrant_client

logger = logging.getLogger("second_brain.document_service")


class DocumentService:
    def __init__(
        self,
        document_repository: DocumentRepository,
        db: Session,
        dispatch_processing: Callable[[uuid.UUID], Any] | None = None,
    ):
        self.document_repository = document_repository
        self.db = db
        self._dispatch_processing = dispatch_processing

    async def upload(self, file: UploadFile, user_id: uuid.UUID) -> Document:
        """
        Validate -> store on disk -> reject duplicates -> create Document row
        (PENDING). Returns immediately after the DB row is created; processing
        is dispatched via the injected callback if one was provided.

        Duplicate detection is per user: the same user cannot have two active
        (non-failed, non-deleting) documents with the same SHA-256. The check
        is not atomic with the insert, so two identical concurrent uploads by
        the same user can both pass; a partial unique index would close that.
        """
        file_type = validate_file_type(file.filename, file.content_type)

        document_id = uuid.uuid4()
        storage_path = build_storage_path(user_id, document_id, file.filename)
        try:
            bytes_written = await save_upload_file(file, storage_path)
            validate_magic_bytes(storage_path, file_type)
            content_sha256 = _sha256_of_file(storage_path)
            existing = self.document_repository.find_active_by_hash(user_id, content_sha256)
            if existing is not None:
                raise DuplicateDocumentException(str(existing.id))
        except Exception:
            # Remove the whole {user_id}/{document_id}/ directory, not just the
            # file: save_upload_file only unlinks the file it wrote.
            delete_document_directory(user_id=user_id, document_id=document_id)
            raise

        document = Document(
            id=document_id,
            user_id=user_id,
            filename=Path(file.filename).name,
            file_type=file_type,
            file_path=str(storage_path),
            file_size_bytes=bytes_written,
            content_sha256=content_sha256,
        )
        document = self.document_repository.create(document)

        if self._dispatch_processing is not None:
            self._dispatch_processing(document.id)
        else:
            logger.warning(
                "Document %s created with no dispatch_processing callback configured; "
                "it will remain stuck in PENDING until processed manually.",
                document.id,
            )

        return document

    def get_document(self, document_id: uuid.UUID, user_id: uuid.UUID) -> Document:
        document = self.document_repository.get_by_id_for_user(document_id, user_id)
        if document is None or document.processing_status == ProcessingStatus.DELETING:
            raise DocumentNotFoundException()
        return document

    def list_documents(
        self, user_id: uuid.UUID, limit: int = 50, offset: int = 0
    ) -> tuple[list[Document], int]:
        return self.document_repository.list_for_user(user_id, limit=limit, offset=offset)

    def delete_document(self, document_id: uuid.UUID, user_id: uuid.UUID) -> None:
        """
        Ordered, retryable delete:

          1. Mark the row DELETING and commit. This hides it from reads and
             fences ingestion (its conditional writes stop matching).
          2. Delete vectors, then files. Any failure raises
             DocumentDeletionFailedException and leaves the row DELETING; the
             client retries DELETE, which re-runs steps 2-3 (both idempotent).
          3. Delete the row.

        Failing closed (row stays hidden in DELETING) avoids the half state
        of a visible document whose vectors are already gone. Stuck DELETING
        rows from a crash in step 2 are re-deleted on the next DELETE call.
        """
        # Not get_document(): that hides DELETING rows, but a retry must still reach them.
        document = self.document_repository.get_by_id_for_user(document_id, user_id)
        if document is None:
            raise DocumentNotFoundException()

        doc_dir = Path(document.file_path).parent  # capture before commit expires the instance
        self.document_repository.mark_deleting(document)

        try:
            VectorRepository(get_qdrant_client()).delete_by_document(document_id=document_id, user_id=user_id)
            delete_document_directory(user_id=user_id, document_id=document_id)
            # delete_document_directory is best-effort (ignore_errors); verify the directory is gone.
            if doc_dir.exists():
                raise OSError(f"document directory still exists: {doc_dir}")
        except Exception as exc:  # noqa: BLE001 - any side-effect failure must keep the row DELETING
            logger.exception("Delete of document %s incomplete; row left DELETING for retry", document_id)
            raise DocumentDeletionFailedException() from exc

        if not self.document_repository.delete_for_user(document_id, user_id):
            # Only reachable if a concurrent delete already removed the row.
            logger.warning("Document %s row already gone at final delete step", document_id)


def _sha256_of_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()
