"""Shared pytest fixtures and deterministic fakes for offline unit testing."""

from __future__ import annotations

import math
import re
from collections import Counter

import pymupdf
import pytest

from app.config import Settings
from app.rag import RAGPipeline
from app.vector_store import VectorStore

# Deterministic keyword-bucket vocabulary for lightweight bag-of-words embeddings
_VOCAB = [
    "reinforcement",
    "learning",
    "agent",
    "environment",
    "reward",
    "policy",
    "state",
    "action",
    "supervised",
    "classification",
    "regression",
    "labels",
    "neural",
    "network",
    "backpropagation",
    "gradient",
    "descent",
    "retrieval",
    "augmented",
    "generation",
    "rag",
    "embedding",
    "vector",
    "chromadb",
    "chunk",
    "citation",
    "quantum",
    "photosynthesis",
    "mars",
]


class FakeEmbeddingProvider:
    """Deterministic local embedding provider requiring no API key or network."""

    def __init__(self) -> None:
        self.doc_calls = 0
        self.query_calls = 0

    def _embed(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        counts = Counter(tokens)
        vec = [float(counts.get(word, 0)) for word in _VOCAB]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            # Return a distinct orthogonal fallback vector for completely out-of-vocab text
            fallback = [0.0] * len(_VOCAB)
            fallback[-1] = 1.0
            return fallback
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)


class FakeAnswerGenerator:
    """Deterministic answer generator capturing prompts sent by the RAG pipeline."""

    def __init__(self, response: str = "Mocked grounded answer. [Source 1]") -> None:
        self.response = response
        self.calls = 0
        self.last_system_prompt: str | None = None
        self.last_user_prompt: str | None = None

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.response


def build_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real in-memory PDF document from a list of page text strings."""
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        if page_text:
            rect = pymupdf.Rect(50, 50, 545, 780)
            page.insert_textbox(rect, page_text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    """Isolated Settings instance pointing to temporary directories."""
    return Settings(
        gemini_api_key="test-key-not-used",
        chunk_size=800,
        chunk_overlap=100,
        top_k=4,
        min_relevance_score=0.35,
        max_file_size_mb=5,
        max_documents_per_session=5,
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
    )


@pytest.fixture
def vector_store() -> VectorStore:
    """In-memory ephemeral VectorStore for isolated tests."""
    return VectorStore(client=None)


@pytest.fixture
def fake_embeddings() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def fake_generator() -> FakeAnswerGenerator:
    return FakeAnswerGenerator()


@pytest.fixture
def rag_pipeline(
    test_settings: Settings,
    vector_store: VectorStore,
    fake_embeddings: FakeEmbeddingProvider,
    fake_generator: FakeAnswerGenerator,
) -> RAGPipeline:
    return RAGPipeline(
        settings=test_settings,
        vector_store=vector_store,
        embedding_provider=fake_embeddings,
        answer_generator=fake_generator,
    )
