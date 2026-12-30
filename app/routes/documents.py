"""Document management endpoints: upload, list, and delete PDFs."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.dependencies import (
    classify_gemini_error,
    enforce_rate_limit,
    get_rag_pipeline,
    get_session_id,
    get_vector_store,
)
from app.ingestion import (
    DocumentLimitError,
    DuplicateDocumentError,
    EmptyPDFError,
    FileSizeLimitError,
    IngestionError,
    InvalidPDFError,
    sanitize_filename,
)
from app.rag import RAGPipeline
from app.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadItem,
    DocumentUploadResponse,
)
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
    dependencies=[Depends(enforce_rate_limit)],
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload one or more PDF study documents",
)
async def upload_documents(
    files: list[UploadFile] = File(..., description="One or more PDF files to index."),
    session_id: str = Depends(get_session_id),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> DocumentUploadResponse:
    """Extract, chunk, embed, and store uploaded PDFs in the caller's session."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be uploaded.",
        )

    results: list[DocumentUploadItem] = []
    uploaded_count = 0
    duplicate_count = 0
    failed_count = 0

    for upload in files:
        file_name = sanitize_filename(upload.filename or "uploaded_document.pdf")
        try:
            data = await upload.read()
            if not file_name.lower().endswith(".pdf"):
                raise InvalidPDFError("Only PDF files (.pdf) are accepted.")

            metadata = pipeline.ingest_pdf(
                session_id=session_id,
                file_name=file_name,
                data=data,
            )
            uploaded_count += 1
            results.append(
                DocumentUploadItem(
                    file_name=metadata.file_name,
                    status="processed",
                    document_id=metadata.document_id,
                    page_count=metadata.page_count,
                    non_empty_pages=metadata.non_empty_pages,
                    chunk_count=metadata.chunk_count,
                    message="Document processed and indexed successfully.",
                )
            )
        except DuplicateDocumentError as exc:
            duplicate_count += 1
            results.append(
                DocumentUploadItem(
                    file_name=file_name,
                    status="duplicate",
                    message=str(exc),
                )
            )
        except (InvalidPDFError, EmptyPDFError, FileSizeLimitError, DocumentLimitError) as exc:
            failed_count += 1
            results.append(
                DocumentUploadItem(
                    file_name=file_name,
                    status="failed",
                    message=str(exc),
                )
            )
        except IngestionError as exc:
            failed_count += 1
            results.append(
                DocumentUploadItem(
                    file_name=file_name,
                    status="failed",
                    message=str(exc),
                )
            )
        except Exception as exc:
            logger.warning("Unexpected error ingesting '%s' for session '%s': %s", file_name, session_id, type(exc).__name__)
            _, friendly_msg = classify_gemini_error(exc)
            failed_count += 1
            results.append(
                DocumentUploadItem(
                    file_name=file_name,
                    status="failed",
                    message=friendly_msg,
                )
            )
        finally:
            await upload.close()

    return DocumentUploadResponse(
        session_id=session_id,
        uploaded_count=uploaded_count,
        duplicate_count=duplicate_count,
        failed_count=failed_count,
        results=results,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents in the current session",
)
def list_documents(
    session_id: str = Depends(get_session_id),
    vector_store: VectorStore = Depends(get_vector_store),
) -> DocumentListResponse:
    """Return metadata for all documents indexed under the caller's session."""
    docs = vector_store.list_documents(session_id)
    summaries = [DocumentSummary(**doc) for doc in docs]
    return DocumentListResponse(
        session_id=session_id,
        count=len(summaries),
        documents=summaries,
    )


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete an uploaded document from the current session",
)
def delete_document(
    document_id: str,
    session_id: str = Depends(get_session_id),
    vector_store: VectorStore = Depends(get_vector_store),
) -> DeleteDocumentResponse:
    """Delete all indexed chunks for `document_id` inside the caller's session."""
    deleted_chunks = vector_store.delete_document(session_id, document_id)
    if deleted_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found in this session.",
        )

    return DeleteDocumentResponse(
        session_id=session_id,
        document_id=document_id,
        deleted_chunks=deleted_chunks,
        message="Document deleted successfully.",
    )
