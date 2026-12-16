"""
Shared enums/constants for the document module.

Defined once here so the ORM model, Pydantic schemas, and service layer
all reference the same values instead of duplicating string literals.
"""
from enum import Enum


class FileType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "markdown"
    HTML = "html"
    CSV = "csv"


class ProcessingStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    # Set by DocumentService.delete_document before any side effects. Hidden
    # from list/get and never overwritten by ingestion.
    DELETING = "deleting"


class MessageRole(str, Enum):
    """Role of a chat message within a conversation."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


# Maps an accepted file extension to its FileType, and doubles as the
# allow-list for upload validation — any extension not in this dict is
# rejected outright.
ALLOWED_EXTENSIONS: dict[str, FileType] = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".txt": FileType.TXT,
    ".md": FileType.MARKDOWN,
    ".markdown": FileType.MARKDOWN,
    ".html": FileType.HTML,
    ".htm": FileType.HTML,
    ".csv": FileType.CSV,
}

# Accepted MIME types per extension, used as a second validation signal
# alongside the extension (defense against a mismatched/spoofed
# Content-Type or a renamed file extension).
ALLOWED_CONTENT_TYPES: dict[FileType, set[str]] = {
    FileType.PDF: {"application/pdf"},
    FileType.DOCX: {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    },
    FileType.TXT: {"text/plain", "application/octet-stream"},
    FileType.MARKDOWN: {"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"},
    FileType.HTML: {
        "text/html",
        "application/xhtml+xml",
        "application/octet-stream",
    },
    FileType.CSV: {"text/csv", "application/csv", "text/plain", "application/octet-stream"},
}

# Binary types with reliable signatures. A file declared as one of these
# MUST start with its signature; a file detected as one of these is
# rejected for any other declared type. Text-based types (TXT, Markdown,
# HTML, CSV) have no signature and are validated by content heuristics.
MAGIC_BYTES: dict[FileType, list[bytes]] = {
    FileType.PDF: [b"%PDF"],
    FileType.DOCX: [b"PK\x03\x04"],
}

# Plain-text types that must not contain NUL bytes in their head.
TEXT_TYPES: frozenset[FileType] = frozenset({FileType.TXT, FileType.MARKDOWN, FileType.CSV})

# Bytes read from the head of an upload for signature/NUL sniffing.
MAGIC_BYTES_READ_SIZE = 1024

# Ingestion pipeline status labels (for structured logging).
PIPELINE_STEPS = [
    "validate",
    "extract",
    "clean",
    "chunk",
    "embed",
    "store",
    "finalize",
]
