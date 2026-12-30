"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly typed configuration for NotesGPT."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Gemini API settings
    gemini_api_key: str = Field(default="", description="Optional server default Google Gemini API key.")
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Default Gemini chat model name for grounded generation.",
    )
    gemini_fallback_models: str = Field(
        default="gemini-3.5-flash-lite,gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.0-flash",
        description="Comma-separated Gemini chat models tried in order when a model is unavailable.",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini embedding model name.",
    )
    gemini_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Low temperature keeps answers grounded and consistent.",
    )

    # RAG pipeline settings
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_relevance_score: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity (1 - cosine_distance) to accept context.",
    )

    # Upload limits
    max_file_size_mb: int = Field(default=20, ge=1, le=100)
    max_documents_per_session: int = Field(default=10, ge=1, le=100)

    # API & Security settings
    cors_origins: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins.",
    )
    rate_limit_requests: int = Field(
        default=30,
        ge=1,
        le=1000,
        description="Maximum API requests per window per client/session.",
    )
    rate_limit_window_seconds: int = Field(
        default=60,
        ge=1,
        le=3600,
        description="Sliding window length in seconds for rate limiting.",
    )

    # Local persistence paths
    chroma_persist_dir: Path = Field(default=Path("./data/chroma_db"))
    upload_dir: Path = Field(default=Path("./data/uploads"))

    # Retry settings for external Gemini API calls
    api_max_retries: int = Field(default=3, ge=1, le=10)
    api_retry_min_seconds: float = Field(default=1.0, gt=0.0)
    api_retry_max_seconds: float = Field(default=8.0, gt=0.0)

    # Standardized fallback answer when context is insufficient
    not_found_message: str = Field(
        default="Not found in the uploaded notes.",
        description="Exact response returned when evidence is missing.",
    )

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return origins or ["*"]

    @property
    def fallback_model_list(self) -> list[str]:
        models = [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]
        if self.gemini_model and self.gemini_model not in models:
            models.insert(0, self.gemini_model)
        return models

    def ensure_directories(self) -> None:
        """Create local storage directories if they do not exist."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def require_gemini_api_key(self) -> str:
        """Return the configured Gemini API key or raise a clear error."""
        key = self.gemini_api_key.strip()
        if not key or key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and "
                "set a valid Google Gemini API key."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
