"""FastAPI application entrypoint for NotesGPT."""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.config import Settings, get_settings
from app.dependencies import (
    classify_gemini_error,
    enforce_rate_limit,
    get_gemini_api_key,
    get_gemini_model,
)
from app.rag import GeminiAnswerGenerator
from app.routes import documents, questions, study
from app.schemas import HealthResponse, ValidateKeyResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the NotesGPT FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="NotesGPT API",
        description=(
            "Backend REST API for NotesGPT — an AI-powered study assistant using "
            "Retrieval-Augmented Generation (RAG), Gemini, and ChromaDB with page-level citations."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "X-Session-ID",
            "X-Gemini-API-Key",
            "X-Gemini-Model",
        ],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal server error occurred."},
        )

    @app.get(
        "/",
        tags=["System"],
        summary="API root overview",
    )
    def root() -> dict[str, str]:
        return {
            "service": "NotesGPT API",
            "version": __version__,
            "status": "ok",
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
        }

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Service health check",
    )
    def health_check(cfg: Settings = Depends(get_settings)) -> HealthResponse:
        configured = bool(
            cfg.gemini_api_key.strip()
            and cfg.gemini_api_key.strip() != "your_gemini_api_key_here"
        )
        return HealthResponse(
            status="ok",
            service="NotesGPT",
            version=__version__,
            gemini_configured=configured,
            available_models=cfg.fallback_model_list,
        )

    @app.post(
        "/validate-key",
        response_model=ValidateKeyResponse,
        tags=["System"],
        summary="Validate a user-supplied Google Gemini API key",
        dependencies=[Depends(enforce_rate_limit)],
    )
    def validate_key(
        cfg: Settings = Depends(get_settings),
        api_key: str = Depends(get_gemini_api_key),
        model_name: str = Depends(get_gemini_model),
    ) -> ValidateKeyResponse:
        try:
            gen = GeminiAnswerGenerator(
                settings=cfg,
                api_key_override=api_key,
                model_override=model_name,
            )
            gen.generate(
                system_prompt="Reply with the single word OK.",
                user_prompt="ping",
            )
            return ValidateKeyResponse(
                valid=True,
                message=f"Google Gemini API key verified! Active model: {gen.active_model}",
                active_model=gen.active_model,
                available_models=cfg.fallback_model_list,
                embedding_model=cfg.gemini_embedding_model,
            )
        except Exception as exc:
            _, friendly_message = classify_gemini_error(exc)
            return ValidateKeyResponse(
                valid=False,
                message=friendly_message,
                available_models=cfg.fallback_model_list,
                embedding_model=cfg.gemini_embedding_model,
            )

    app.include_router(documents.router)
    app.include_router(questions.router)
    app.include_router(study.router)
    return app


app = create_app()
