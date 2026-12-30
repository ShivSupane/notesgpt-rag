"""Pydantic schemas shared across the Core RAG pipeline and future API layer."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text for a single PDF page."""

    page_number: int = Field(..., ge=1, description="1-based original PDF page number.")
    text: str = Field(..., description="Cleaned text extracted from the page.")


class DocumentMetadata(BaseModel):
    """Metadata stored for each ingested PDF document."""

    document_id: str = Field(..., description="Unique identifier for the document.")
    session_id: str = Field(..., description="Owner session identifier for isolation.")
    file_name: str = Field(..., description="Original uploaded file name.")
    file_hash: str = Field(..., description="SHA-256 hex digest of raw PDF bytes.")
    page_count: int = Field(..., ge=1, description="Total pages in the PDF.")
    non_empty_pages: int = Field(..., ge=1, description="Pages containing extractable text.")
    chunk_count: int = Field(..., ge=1, description="Number of indexed text chunks.")
    status: Literal["processed", "duplicate", "failed"] = "processed"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TextChunk(BaseModel):
    """Page-aware text chunk ready for embedding and vector storage."""

    chunk_id: str
    document_id: str
    session_id: str
    file_name: str
    file_hash: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    text: str


class RetrievedChunk(BaseModel):
    """A chunk returned by similarity search with its relevance score."""

    chunk_id: str
    document_id: str
    file_name: str
    page_number: int = Field(..., ge=1)
    text: str
    distance: float = Field(..., description="ChromaDB cosine distance (lower is closer).")
    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized cosine similarity: max(0.0, min(1.0, 1.0 - distance)).",
    )


class SourceCitation(BaseModel):
    """Evidence-backed citation referencing an actual uploaded PDF page."""

    document_id: str
    file_name: str
    page_number: int = Field(..., ge=1)
    excerpt: str = Field(..., description="Supporting text excerpt from the retrieved chunk.")
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class RAGResponse(BaseModel):
    """Grounded answer produced by the RAG pipeline."""

    question: str
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    grounded: bool = Field(
        ...,
        description="True if answer is supported by retrieved context; False if not found.",
    )
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)


# --- Phase 2: FastAPI Request / Response Schemas ---


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: Literal["ok"] = "ok"
    service: str = "NotesGPT"
    version: str
    gemini_configured: bool
    available_models: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Summary of an indexed document returned by GET /documents."""

    document_id: str
    file_name: str
    file_hash: str
    chunk_count: int = Field(..., ge=1)
    pages_indexed: list[int] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Response for GET /documents."""

    session_id: str
    count: int
    documents: list[DocumentSummary] = Field(default_factory=list)


class DocumentUploadItem(BaseModel):
    """Per-file outcome inside a multi-PDF upload response."""

    file_name: str
    status: Literal["processed", "duplicate", "failed"]
    document_id: str | None = None
    page_count: int | None = None
    non_empty_pages: int | None = None
    chunk_count: int | None = None
    message: str


class DocumentUploadResponse(BaseModel):
    """Response for POST /documents/upload."""

    session_id: str
    uploaded_count: int
    duplicate_count: int
    failed_count: int
    results: list[DocumentUploadItem] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Response for DELETE /documents/{document_id}."""

    session_id: str
    document_id: str
    deleted_chunks: int
    message: str


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_relevance_score: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval.",
    )


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    session_id: str
    question: str
    answer: str
    grounded: bool
    sources: list[SourceCitation] = Field(default_factory=list)


# --- Phase 3: Study Features (Summarization & Quiz) ---


class SummarizeRequest(BaseModel):
    """Request body for POST /summarize."""

    document_id: str = Field(..., min_length=1, description="ID of an uploaded document.")


class KeyDefinition(BaseModel):
    """A key term and definition grounded in the selected document."""

    term: str
    definition: str
    file_name: str
    page_number: int = Field(..., ge=1)


class SummarizeResponse(BaseModel):
    """Structured educational summary returned by POST /summarize."""

    session_id: str
    document_id: str
    file_name: str
    short_summary: str
    important_concepts: list[str] = Field(default_factory=list)
    key_definitions: list[KeyDefinition] = Field(default_factory=list)
    revision_points: list[str] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)


class QuizGenerateRequest(BaseModel):
    """Request body for POST /quiz/generate."""

    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs. Omit to generate from all session documents.",
    )


class QuizOption(BaseModel):
    """A single multiple-choice option."""

    label: Literal["A", "B", "C", "D"]
    text: str


class PublicQuizQuestion(BaseModel):
    """Quiz question exposed BEFORE submission (correct answer & explanation hidden)."""

    question_id: str
    question: str
    options: list[QuizOption] = Field(..., min_length=4, max_length=4)


class QuizGenerateResponse(BaseModel):
    """Response for POST /quiz/generate (never reveals answers)."""

    session_id: str
    quiz_id: str
    question_count: int
    source_files: list[str] = Field(default_factory=list)
    questions: list[PublicQuizQuestion] = Field(default_factory=list)


class QuizAnswerSubmission(BaseModel):
    """Student's selected option for one quiz question."""

    question_id: str
    selected_option: Literal["A", "B", "C", "D"]


class QuizSubmitRequest(BaseModel):
    """Request body for POST /quiz/submit."""

    quiz_id: str = Field(..., min_length=1)
    answers: list[QuizAnswerSubmission] = Field(..., min_length=1)


class QuizQuestionResult(BaseModel):
    """Graded result for a single quiz question returned after submission."""

    question_id: str
    question: str
    selected_option: Literal["A", "B", "C", "D"] | None
    correct_option: Literal["A", "B", "C", "D"]
    is_correct: bool
    explanation: str
    file_name: str
    page_number: int = Field(..., ge=1)


class QuizSubmitResponse(BaseModel):
    """Response for POST /quiz/submit with total score and references."""

    session_id: str
    quiz_id: str
    score: int
    total_questions: int
    percentage: float
    results: list[QuizQuestionResult] = Field(default_factory=list)


# --- BYOK (Bring Your Own Google Gemini API Key) ---


class ValidateKeyResponse(BaseModel):
    """Response for POST /validate-key verifying a user's Google Gemini API key."""

    valid: bool
    message: str
    active_model: str | None = None
    available_models: list[str] = Field(default_factory=list)
    embedding_model: str | None = None
