"""Embedding provider abstraction and Google Gemini embeddings with retries."""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of document texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a single search query."""
        ...


class GeminiEmbeddingProvider:
    """Google Gemini text embedding provider with retry logic."""

    def __init__(self, settings: Settings, api_key_override: str | None = None) -> None:
        api_key = (
            api_key_override.strip()
            if api_key_override and api_key_override.strip()
            else settings.require_gemini_api_key()
        )
        self._model_name = settings.gemini_embedding_model
        self._max_retries = settings.api_max_retries
        self._min_wait = settings.api_retry_min_seconds
        self._max_wait = settings.api_retry_max_seconds
        self._client = GoogleGenerativeAIEmbeddings(
            model=self._model_name,
            google_api_key=api_key,
        )

    def _run_with_retry(self, func, *args):
        @retry(
            reraise=True,
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(min=self._min_wait, max=self._max_wait),
            retry=retry_if_exception_type((TimeoutError, ConnectionError, RuntimeError, OSError)),
        )
        def _execute():
            return func(*args)

        return _execute()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        logger.debug("Generating embeddings for %d chunks using %s", len(texts), self._model_name)
        return self._run_with_retry(self._client.embed_documents, texts)

    def embed_query(self, text: str) -> list[float]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        logger.debug("Generating query embedding using %s", self._model_name)
        return self._run_with_retry(self._client.embed_query, cleaned)
