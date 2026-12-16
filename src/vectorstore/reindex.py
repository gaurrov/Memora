"""
Offline reindex into a hybrid (dense + sparse) versioned collection.

    python -m src.vectorstore.reindex --version v2 [--swap] [--batch N]

Creates `<QDRANT_COLLECTION_NAME>_<version>` with the hybrid layout, then for
every COMPLETED document: reload the file from disk -> split -> embed ->
delete the document's points in the target -> upsert (per-user payloads).
Point ids are deterministic, so re-running is idempotent and also picks up
documents ingested since the previous run. Failures are reported per document
and do not stop the run; `--swap` is skipped when any document failed.

With `--swap` the logical name (QDRANT_COLLECTION_NAME) is atomically repointed
at the new collection. The old collection is kept for rollback.

Caveats: documents uploaded or deleted while a run is in progress are only
reflected on the next run. Vectors of documents deleted after the scan remain
in the target until it is dropped. If QDRANT_COLLECTION_NAME is still a concrete
collection (not an alias), swap is refused: migrate it per collection_manager's
docstring first.
"""
import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from qdrant_client import QdrantClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.core.constants import ProcessingStatus
from src.models.document_model import Document
from src.rag.loaders.loader_factory import get_loader
from src.rag.splitters.text_splitter import TextChunk, TextSplitterService
from src.repositories.vector_repository import VectorRepository
from src.vectorstore.collection_manager import (
    create_versioned_collection,
    is_hybrid_collection,
    swap_alias,
)

logger = logging.getLogger("second_brain.reindex")


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class ReindexReport:
    collection: str
    total: int = 0
    succeeded: int = 0
    points: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (document_id, error)


def _embed(embedder: Embedder, chunks: list[TextChunk], batch: int) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch):
        vectors.extend(embedder.embed_documents([c.content for c in chunks[start:start + batch]]))
    return vectors


def reindex(
    session: Session,
    client: QdrantClient,
    embedder: Embedder,
    *,
    version: str,
    batch: int = 64,
    swap: bool = False,
    splitter: TextSplitterService | None = None,
) -> ReindexReport:
    """Rebuild every completed document into `<base>_<version>`; see module docstring."""
    if batch < 1:
        raise ValueError("batch must be >= 1")
    base = settings.QDRANT_COLLECTION_NAME
    if swap and base in {c.name for c in client.get_collections().collections}:
        raise RuntimeError(f"'{base}' is a concrete collection, not an alias; migrate it before --swap")
    name = create_versioned_collection(client, version, hybrid=True, exist_ok=True)
    if not is_hybrid_collection(client.get_collection(name)):
        raise RuntimeError(f"collection '{name}' exists but is not a hybrid collection; use a new --version")

    repo = VectorRepository(client, collection_name=name)
    splitter = splitter or TextSplitterService()
    documents = session.scalars(
        select(Document)
        .where(Document.processing_status == ProcessingStatus.COMPLETED)
        .order_by(Document.created_at, Document.id)
    ).all()
    report = ReindexReport(collection=name, total=len(documents))

    for document in documents:
        try:
            chunks = splitter.split_pages(get_loader(document.file_type).load(Path(document.file_path)))
            if not chunks:
                raise ValueError("no usable text chunks")
            vectors = _embed(embedder, chunks, batch)
            repo.delete_by_document(document_id=document.id, user_id=document.user_id)
            report.points += repo.upsert_chunks(
                document.user_id, document.id, document.filename, chunks, vectors
            )
            report.succeeded += 1
        except Exception as exc:  # noqa: BLE001 - one bad document must not abort the whole migration
            logger.exception("Reindex failed for document %s", document.id)
            report.failed.append((str(document.id), str(exc)[:500]))

    if swap:
        if report.failed:
            logger.error("Skipping alias swap: %d document(s) failed", len(report.failed))
        else:
            swap_alias(client, settings.QDRANT_COLLECTION_NAME, name)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="version tag, e.g. v2 -> <base>_v2")
    parser.add_argument("--swap", action="store_true", help="repoint QDRANT_COLLECTION_NAME at the new collection")
    parser.add_argument("--batch", type=int, default=64, help="chunks per embedding call (default 64)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Deferred imports keep the module importable (and testable) without DB/model side effects.
    from src.db.session import SessionLocal
    from src.services.embedding_service import EmbeddingService
    from src.vectorstore.qdrant_client import get_qdrant_client

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.batch < 1:
        raise SystemExit("--batch must be >= 1")

    with SessionLocal() as session:
        report = reindex(
            session,
            get_qdrant_client(),
            EmbeddingService(),
            version=args.version,
            batch=args.batch,
            swap=args.swap,
        )
    print(
        f"collection={report.collection} documents={report.total} succeeded={report.succeeded} "
        f"failed={len(report.failed)} points={report.points} swapped={args.swap and not report.failed}"
    )
    for document_id, error in report.failed:
        print(f"  FAILED {document_id}: {error}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
