"""Unit tests for PDF ingestion, validation, hashing, and page-aware chunking."""

from __future__ import annotations

import pytest

from app.ingestion import (
    EmptyPDFError,
    FileSizeLimitError,
    InvalidPDFError,
    chunk_pages,
    compute_file_hash,
    extract_pages_from_bytes,
    process_pdf_bytes,
    sanitize_filename,
    validate_session_id,
)
from tests.conftest import build_pdf_bytes


def test_extract_pages_preserves_page_numbers():
    pdf_bytes = build_pdf_bytes(
        [
            "Page one covers reinforcement learning fundamentals.",
            "",
            "Page three discusses supervised learning and labels.",
        ]
    )
    pages, total_pages = extract_pages_from_bytes(pdf_bytes)

    assert total_pages == 3
    assert [p.page_number for p in pages] == [1, 3]
    assert "reinforcement learning" in pages[0].text
    assert "supervised learning" in pages[1].text


def test_chunk_pages_never_merges_different_pages():
    pdf_bytes = build_pdf_bytes(
        [
            "Reinforcement learning agent interacts with environment. " * 25,
            "Supervised learning uses labeled datasets for classification. " * 25,
        ]
    )
    pages, _ = extract_pages_from_bytes(pdf_bytes)
    chunks = chunk_pages(
        pages=pages,
        document_id="doc123",
        session_id="sess1",
        file_name="ml_notes.pdf",
        file_hash="abc123",
        chunk_size=400,
        chunk_overlap=50,
    )

    page1_chunks = [c for c in chunks if c.page_number == 1]
    page2_chunks = [c for c in chunks if c.page_number == 2]

    assert len(page1_chunks) >= 2
    assert len(page2_chunks) >= 2
    assert all("Supervised" not in c.text for c in page1_chunks)
    assert all("Reinforcement" not in c.text for c in page2_chunks)
    assert all(len(c.text) <= 400 for c in chunks)


def test_duplicate_file_hash_is_deterministic():
    data_a = build_pdf_bytes(["Same study note content."])
    data_b = build_pdf_bytes(["Different study note content."])

    assert compute_file_hash(data_a) == compute_file_hash(data_a)
    assert compute_file_hash(data_a) != compute_file_hash(data_b)


def test_rejects_empty_bytes_and_non_pdf():
    with pytest.raises(InvalidPDFError):
        extract_pages_from_bytes(b"")

    with pytest.raises(InvalidPDFError):
        extract_pages_from_bytes(b"not a pdf file at all")


def test_rejects_corrupted_pdf_header():
    with pytest.raises(InvalidPDFError):
        extract_pages_from_bytes(b"%PDF-1.4 corrupted binary garbage")


def test_rejects_blank_pdf_with_no_text():
    blank_pdf = build_pdf_bytes(["", "   "])
    with pytest.raises(EmptyPDFError):
        extract_pages_from_bytes(blank_pdf)


def test_rejects_pdf_exceeding_size_limit():
    pdf_bytes = build_pdf_bytes(["Some valid PDF text."])
    with pytest.raises(FileSizeLimitError):
        extract_pages_from_bytes(pdf_bytes, max_size_bytes=100)


def test_chunk_overlap_must_be_less_than_chunk_size():
    pdf_bytes = build_pdf_bytes(["Valid page content."])
    pages, _ = extract_pages_from_bytes(pdf_bytes)
    with pytest.raises(ValueError):
        chunk_pages(
            pages=pages,
            document_id="doc1",
            session_id="sess1",
            file_name="notes.pdf",
            file_hash="hash1",
            chunk_size=200,
            chunk_overlap=200,
        )


def test_process_pdf_bytes_returns_metadata_and_sanitizes_filename():
    pdf_bytes = build_pdf_bytes(["Reinforcement learning notes."])
    metadata, chunks = process_pdf_bytes(
        data=pdf_bytes,
        file_name="../../secret/path/RL_Intro.pdf",
        session_id="student_1",
    )

    assert metadata.file_name == "RL_Intro.pdf"
    assert metadata.session_id == "student_1"
    assert metadata.page_count == 1
    assert metadata.non_empty_pages == 1
    assert metadata.chunk_count == len(chunks)
    assert metadata.status == "processed"


def test_validate_session_id_and_sanitize_filename():
    assert validate_session_id("student-01_ABC") == "student-01_ABC"
    with pytest.raises(ValueError):
        validate_session_id("bad/../session")

    assert sanitize_filename("folder/sub/Lecture_1.pdf") == "Lecture_1.pdf"
    assert sanitize_filename("") == "uploaded_document.pdf"
