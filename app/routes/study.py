"""Study feature endpoints: summarization, quiz generation, and quiz submission."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import (
    classify_gemini_error,
    enforce_rate_limit,
    get_answer_generator,
    get_quiz_store,
    get_session_id,
    get_vector_store,
)
from app.quiz import QuizNotFoundError, QuizStore, generate_quiz, submit_quiz
from app.rag import AnswerGenerator
from app.schemas import (
    QuizGenerateRequest,
    QuizGenerateResponse,
    QuizSubmitRequest,
    QuizSubmitResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from app.summarizer import DocumentNotFoundError, StudyGenerationError, summarize_document
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Study Features"],
    dependencies=[Depends(enforce_rate_limit)],
)


@router.post(
    "/summarize",
    response_model=SummarizeResponse,
    summary="Generate a grounded study summary for an uploaded document",
)
def summarize_notes(
    payload: SummarizeRequest,
    session_id: str = Depends(get_session_id),
    vector_store: VectorStore = Depends(get_vector_store),
    generator: AnswerGenerator = Depends(get_answer_generator),
) -> SummarizeResponse:
    """Summarize the selected PDF with concepts, definitions, revision points, and sources."""
    try:
        return summarize_document(
            session_id=session_id,
            document_id=payload.document_id,
            vector_store=vector_store,
            generator=generator,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except StudyGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.warning("Error summarizing document '%s' for session '%s': %s", payload.document_id, session_id, type(exc).__name__)
        status_code, detail = classify_gemini_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc


@router.post(
    "/quiz/generate",
    response_model=QuizGenerateResponse,
    summary="Generate a 5-question MCQ quiz without revealing answers",
)
def create_quiz(
    payload: QuizGenerateRequest,
    session_id: str = Depends(get_session_id),
    vector_store: VectorStore = Depends(get_vector_store),
    generator: AnswerGenerator = Depends(get_answer_generator),
    quiz_store: QuizStore = Depends(get_quiz_store),
) -> QuizGenerateResponse:
    """Generate 5 MCQs from uploaded documents while keeping answer keys hidden server-side."""
    try:
        return generate_quiz(
            session_id=session_id,
            document_ids=payload.document_ids,
            vector_store=vector_store,
            generator=generator,
            quiz_store=quiz_store,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except StudyGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.warning("Error generating quiz for session '%s': %s", session_id, type(exc).__name__)
        status_code, detail = classify_gemini_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc


@router.post(
    "/quiz/submit",
    response_model=QuizSubmitResponse,
    summary="Submit quiz answers and receive score, explanations, and citations",
)
def grade_quiz(
    payload: QuizSubmitRequest,
    session_id: str = Depends(get_session_id),
    quiz_store: QuizStore = Depends(get_quiz_store),
) -> QuizSubmitResponse:
    """Grade student answers against the hidden session-isolated answer key."""
    try:
        return submit_quiz(
            session_id=session_id,
            quiz_id=payload.quiz_id,
            answers=payload.answers,
            quiz_store=quiz_store,
        )
    except QuizNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
