"""Question-answering endpoint powered by the grounded RAG pipeline."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import (
    classify_gemini_error,
    enforce_rate_limit,
    get_rag_pipeline,
    get_session_id,
)
from app.rag import RAGPipeline
from app.schemas import AskRequest, AskResponse

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Questions"],
    dependencies=[Depends(enforce_rate_limit)],
)


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question grounded in uploaded study materials",
)
def ask_question(
    payload: AskRequest,
    session_id: str = Depends(get_session_id),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> AskResponse:
    """Retrieve relevant PDF chunks and generate a cited, grounded answer."""
    cleaned = payload.question.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace only.",
        )

    try:
        rag_result = pipeline.ask(
            session_id=session_id,
            question=cleaned,
            top_k=payload.top_k,
            min_relevance_score=payload.min_relevance_score,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.warning("Error answering question for session '%s': %s", session_id, type(exc).__name__)
        status_code, detail = classify_gemini_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc

    return AskResponse(
        session_id=session_id,
        question=rag_result.question,
        answer=rag_result.answer,
        grounded=rag_result.grounded,
        sources=rag_result.sources,
    )
