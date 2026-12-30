"""FastAPI dependency injection providers for NotesGPT."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings, get_settings
from app.embeddings import GeminiEmbeddingProvider
from app.ingestion import validate_session_id
from app.quiz import QuizStore
from app.rag import AnswerGenerator, GeminiAnswerGenerator, RAGPipeline
from app.rate_limit import SlidingWindowRateLimiter
from app.vector_store import VectorStore


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return a singleton persistent VectorStore."""
    settings = get_settings()
    settings.ensure_directories()
    return VectorStore(persist_dir=settings.chroma_persist_dir)


@lru_cache(maxsize=1)
def get_rate_limiter() -> SlidingWindowRateLimiter:
    """Return a singleton sliding-window rate limiter."""
    settings = get_settings()
    return SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )


@lru_cache(maxsize=1)
def get_quiz_store() -> QuizStore:
    """Return a singleton in-memory QuizStore keeping answer keys hidden."""
    return QuizStore()


def validate_google_api_key_format(api_key: str) -> str:
    """Perform basic sanity validation on a user-supplied Google Gemini API key.

    Google AI Studio issues multiple key formats (e.g., classic `AIza...` and newer `AQ....`),
    so we only reject empty/malformed values and obvious non-Google provider prefixes,
    then rely on a live Gemini call (`/validate-key`) to verify the key actually works.
    """
    cleaned = api_key.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please enter your Google Gemini API key in the API Key settings.",
        )
    if " " in cleaned or len(cleaned) < 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "That doesn't look like a valid Google Gemini API key. "
                "Generate one free at https://aistudio.google.com/apikey"
            ),
        )
    non_google_prefixes = ("sk-", "gsk_", "xai-", "hf_", "pplx-")
    if cleaned.startswith(non_google_prefixes):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Only Google Gemini API keys are accepted (not OpenAI/other providers). "
                "Generate one free at https://aistudio.google.com/apikey"
            ),
        )
    return cleaned


def classify_gemini_error(exc: Exception) -> tuple[int, str]:
    """Map Gemini API errors to user-friendly HTTP status codes and messages."""
    msg = str(exc).lower()
    if (
        "api_key_invalid" in msg
        or "api key not valid" in msg
        or "invalid api key" in msg
        or "401" in msg
        or "unauthenticated" in msg
        or "permission_denied" in msg
        or "403" in msg
    ):
        return (
            status.HTTP_401_UNAUTHORIZED,
            "Your Google Gemini API key was rejected as invalid or unauthorized. "
            "Please check or replace it in Settings.",
        )
    if "quota" in msg or "rate" in msg or "429" in msg or "resource_exhausted" in msg:
        return (
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Your Google Gemini API key hit its rate limit or quota. "
            "Please wait a moment and try again.",
        )
    if "not_found" in msg or "404" in msg or "no longer available" in msg:
        return (
            status.HTTP_502_BAD_GATEWAY,
            "The selected Gemini model is not available for this API key. "
            "Switch the model selector to Auto or try another model.",
        )
    return (
        status.HTTP_502_BAD_GATEWAY,
        "The Gemini API returned an error. Please verify your API key and try again.",
    )


def get_gemini_api_key(
    x_gemini_api_key: str | None = Header(
        default=None,
        alias="X-Gemini-API-Key",
        description="User's own Google Gemini API key (sent per-request, never stored on server).",
    ),
    settings: Settings = Depends(get_settings),
) -> str:
    """Resolve the active Gemini API key from request header or server default."""
    if x_gemini_api_key is not None and x_gemini_api_key.strip():
        return validate_google_api_key_format(x_gemini_api_key)

    try:
        return settings.require_gemini_api_key()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No Google Gemini API key provided. Add your own key in the website settings.",
        ) from exc


def get_gemini_model(
    x_gemini_model: str | None = Header(
        default="auto",
        alias="X-Gemini-Model",
        description="Optional Gemini model name or 'auto' to use automatic fallback.",
    ),
) -> str:
    """Return requested Gemini model name (sanitized)."""
    return (x_gemini_model or "auto").strip()


def get_answer_generator(
    settings: Settings = Depends(get_settings),
    api_key: str = Depends(get_gemini_api_key),
    model_name: str = Depends(get_gemini_model),
) -> AnswerGenerator:
    """Return a GeminiAnswerGenerator wired to the caller's API key and model."""
    return GeminiAnswerGenerator(
        settings=settings,
        api_key_override=api_key,
        model_override=model_name,
    )


def get_rag_pipeline(
    settings: Settings = Depends(get_settings),
    vector_store: VectorStore = Depends(get_vector_store),
    api_key: str = Depends(get_gemini_api_key),
    model_name: str = Depends(get_gemini_model),
) -> RAGPipeline:
    """Construct a RAGPipeline wired to the caller's Gemini API key and model."""
    embeddings = GeminiEmbeddingProvider(settings, api_key_override=api_key)
    generator = GeminiAnswerGenerator(
        settings=settings,
        api_key_override=api_key,
        model_override=model_name,
    )
    return RAGPipeline(
        settings=settings,
        vector_store=vector_store,
        embedding_provider=embeddings,
        answer_generator=generator,
    )


def get_session_id(
    x_session_id: str | None = Header(
        default="default",
        alias="X-Session-ID",
        description="Session identifier used to isolate documents and vector storage.",
    ),
) -> str:
    """Validate and return the caller's session identifier."""
    raw = x_session_id if x_session_id is not None else "default"
    try:
        return validate_session_id(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def enforce_rate_limit(
    request: Request,
    session_id: str = Depends(get_session_id),
    limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> None:
    """Enforce per-client/session API rate limiting."""
    client_host = request.client.host if request.client else "unknown"
    key = f"{client_host}:{session_id}"
    allowed, retry_after = limiter.check(key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )
