"""PDF validation, text extraction, duplicate hashing, and page-aware chunking."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas import DocumentMetadata, PageContent, TextChunk

SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class IngestionError(Exception):
    """Base exception for PDF ingestion errors."""


class InvalidPDFError(IngestionError):
    """Raised when an uploaded file is not a valid, readable PDF."""


class EmptyPDFError(IngestionError):
    """Raised when a PDF contains no extractable text."""


class FileSizeLimitError(IngestionError):
    """Raised when a PDF exceeds the configured maximum file size."""


class DuplicateDocumentError(IngestionError):
    """Raised when an identical PDF (same SHA-256 hash) already exists in the session."""


class DocumentLimitError(IngestionError):
    """Raised when a session exceeds its maximum allowed document count."""


def compute_file_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw file bytes for duplicate detection."""
    return hashlib.sha256(data).hexdigest()


def validate_session_id(session_id: str) -> str:
    """Validate session identifier to ensure safe isolation and collection naming."""
    cleaned = session_id.strip()
    if not SESSION_ID_PATTERN.match(cleaned):
        raise ValueError(
            "Invalid session_id. Use 1-64 alphanumeric characters, hyphens, or underscores."
        )
    return cleaned


def sanitize_filename(file_name: str) -> str:
    """Strip any directory components from the uploaded file name."""
    base = Path(file_name).name.strip()
    if not base:
        return "uploaded_document.pdf"
    return base


def _clean_page_text(text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHARS_PATTERN.sub("", text)
    # Collapse excessive horizontal spaces on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to a paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pages_from_bytes(
    data: bytes,
    max_size_bytes: int | None = None,
) -> tuple[list[PageContent], int]:
    """Extract text page by page from raw PDF bytes using PyMuPDF.

    Returns:
        Tuple of (non-empty PageContent list with 1-based page numbers, total page count).
    """
    if not data:
        raise InvalidPDFError("Uploaded file is empty.")

    if max_size_bytes is not None and len(data) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise FileSizeLimitError(
            f"File size exceeds the maximum allowed limit of {max_mb:.1f} MB."
        )

    if not data.lstrip().startswith(b"%PDF-"):
        raise InvalidPDFError("File is not a valid PDF document.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError("Unable to open PDF document. File may be corrupted.") from exc

    try:
        if doc.is_encrypted:
            raise InvalidPDFError(
                "Password-protected PDFs are not supported. Please upload an unlocked PDF."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise EmptyPDFError("PDF contains zero pages.")

        pages: list[PageContent] = []
        for page_idx in range(total_pages):
            page = doc[page_idx]
            cleaned = _clean_page_text(page.get_text("text"))
            if cleaned:
                pages.append(PageContent(page_number=page_idx + 1, text=cleaned))

        if not pages:
            raise EmptyPDFError(
                "No extractable text found in PDF. Scanned/image-only PDFs are not supported."
            )

        return pages, total_pages
    finally:
        doc.close()


def extract_pages_from_file(
    file_path: Path,
    max_size_bytes: int | None = None,
) -> tuple[list[PageContent], int, str]:
    """Read a PDF file from disk, extract its pages, and compute its SHA-256 hash."""
    if not file_path.exists() or not file_path.is_file():
        raise InvalidPDFError(f"File not found: {file_path.name}")

    data = file_path.read_bytes()
    file_hash = compute_file_hash(data)
    pages, total_pages = extract_pages_from_bytes(data, max_size_bytes=max_size_bytes)
    return pages, total_pages, file_hash


def chunk_pages(
    pages: list[PageContent],
    document_id: str,
    session_id: str,
    file_name: str,
    file_hash: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Split each PDF page independently into chunks so page numbers are never lost."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[TextChunk] = []
    chunk_index = 0
    for page in pages:
        page_texts = splitter.split_text(page.text)
        for text in page_texts:
            stripped = text.strip()
            if not stripped:
                continue
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}_p{page.page_number}_c{chunk_index}",
                    document_id=document_id,
                    session_id=session_id,
                    file_name=file_name,
                    file_hash=file_hash,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=stripped,
                )
            )
            chunk_index += 1

    if not chunks:
        raise EmptyPDFError("PDF produced zero text chunks after splitting.")

    return chunks


def process_pdf_bytes(
    data: bytes,
    file_name: str,
    session_id: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    max_size_bytes: int | None = None,
    document_id: str | None = None,
) -> tuple[DocumentMetadata, list[TextChunk]]:
    """Validate, extract, and chunk a PDF into page-aware chunks and metadata."""
    safe_session_id = validate_session_id(session_id)
    safe_file_name = sanitize_filename(file_name)
    file_hash = compute_file_hash(data)
    doc_id = document_id or uuid.uuid4().hex[:16]

    pages, total_pages = extract_pages_from_bytes(data, max_size_bytes=max_size_bytes)
    chunks = chunk_pages(
        pages=pages,
        document_id=doc_id,
        session_id=safe_session_id,
        file_name=safe_file_name,
        file_hash=file_hash,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    metadata = DocumentMetadata(
        document_id=doc_id,
        session_id=safe_session_id,
        file_name=safe_file_name,
        file_hash=file_hash,
        page_count=total_pages,
        non_empty_pages=len(pages),
        chunk_count=len(chunks),
        status="processed",
    )
    return metadata, chunks
