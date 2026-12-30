"""Unit tests for the RAG pipeline: retrieval, hallucination control, and session isolation."""

from __future__ import annotations

import pytest

from app.ingestion import DocumentLimitError, DuplicateDocumentError
from app.rag import RAGPipeline
from tests.conftest import FakeAnswerGenerator, FakeEmbeddingProvider, build_pdf_bytes


def test_ingest_and_ask_returns_grounded_answer(
    rag_pipeline: RAGPipeline,
    fake_generator: FakeAnswerGenerator,
):
    pdf_bytes = build_pdf_bytes(
        [
            "Reinforcement learning is a learning approach in which an agent learns through interaction with its environment using reward signals.",
            "Supervised learning maps inputs to labels for classification and regression tasks.",
        ]
    )
    meta = rag_pipeline.ingest_pdf("session_a", "RL_Notes.pdf", pdf_bytes)
    assert meta.page_count == 2

    response = rag_pipeline.ask("session_a", "What is reinforcement learning agent reward?")

    assert response.grounded is True
    assert fake_generator.calls == 1
    assert len(response.sources) >= 1
    assert response.sources[0].file_name == "RL_Notes.pdf"
    assert response.sources[0].page_number == 1


def test_unanswerable_question_blocked_by_relevance_gate(
    rag_pipeline: RAGPipeline,
    fake_generator: FakeAnswerGenerator,
):
    pdf_bytes = build_pdf_bytes(
        ["Reinforcement learning agent interacts with environment to maximize reward."]
    )
    rag_pipeline.ingest_pdf("session_a", "RL_Notes.pdf", pdf_bytes)

    response = rag_pipeline.ask("session_a", "Explain photosynthesis on mars")

    assert response.grounded is False
    assert response.answer == "Not found in the uploaded notes."
    assert response.sources == []
    # Relevance check prevents unnecessary Gemini API call
    assert fake_generator.calls == 0


def test_llm_not_found_response_clears_citations(
    rag_pipeline: RAGPipeline,
    fake_generator: FakeAnswerGenerator,
):
    pdf_bytes = build_pdf_bytes(
        ["Reinforcement learning agent receives reward from environment."]
    )
    rag_pipeline.ingest_pdf("session_a", "RL_Notes.pdf", pdf_bytes)
    fake_generator.response = "Not found in the uploaded notes."

    response = rag_pipeline.ask("session_a", "What is the exact reinforcement learning reward formula?")

    assert response.grounded is False
    assert response.answer == "Not found in the uploaded notes."
    assert response.sources == []


def test_duplicate_document_rejected_without_re_embedding(
    rag_pipeline: RAGPipeline,
    fake_embeddings: FakeEmbeddingProvider,
):
    pdf_bytes = build_pdf_bytes(["Neural network backpropagation uses gradient descent."])
    rag_pipeline.ingest_pdf("session_a", "NN_Module.pdf", pdf_bytes)
    calls_after_first = fake_embeddings.doc_calls

    with pytest.raises(DuplicateDocumentError):
        rag_pipeline.ingest_pdf("session_a", "NN_Copy.pdf", pdf_bytes)

    assert fake_embeddings.doc_calls == calls_after_first


def test_document_limit_per_session_enforced(rag_pipeline: RAGPipeline):
    for i in range(5):
        pdf_bytes = build_pdf_bytes([f"Document number {i} on neural network gradient descent."])
        rag_pipeline.ingest_pdf("session_limit", f"doc_{i}.pdf", pdf_bytes)

    extra_pdf = build_pdf_bytes(["Document number 6 on reinforcement learning."])
    with pytest.raises(DocumentLimitError):
        rag_pipeline.ingest_pdf("session_limit", "doc_5.pdf", extra_pdf)


def test_session_isolation_prevents_cross_user_access(rag_pipeline: RAGPipeline):
    pdf_a = build_pdf_bytes(["Reinforcement learning agent reward policy."])
    pdf_b = build_pdf_bytes(["Supervised learning classification labels regression."])

    rag_pipeline.ingest_pdf("user_a", "UserA_Notes.pdf", pdf_a)
    rag_pipeline.ingest_pdf("user_b", "UserB_Notes.pdf", pdf_b)

    res_a = rag_pipeline.ask("user_a", "What is supervised learning classification?")
    assert res_a.grounded is False
    assert res_a.answer == "Not found in the uploaded notes."

    res_b = rag_pipeline.ask("user_b", "What is supervised learning classification?")
    assert res_b.grounded is True
    assert all(src.file_name == "UserB_Notes.pdf" for src in res_b.sources)


def test_delete_document_removes_it_from_retrieval(rag_pipeline: RAGPipeline, vector_store):
    pdf_bytes = build_pdf_bytes(["ChromaDB stores vector embedding chunks for RAG retrieval."])
    meta = rag_pipeline.ingest_pdf("user_del", "RAG_Notes.pdf", pdf_bytes)

    deleted_count = vector_store.delete_document("user_del", meta.document_id)
    assert deleted_count >= 1

    response = rag_pipeline.ask("user_del", "How does ChromaDB store vector embedding?")
    assert response.grounded is False
    assert response.answer == "Not found in the uploaded notes."


def test_empty_question_raises_value_error(rag_pipeline: RAGPipeline):
    with pytest.raises(ValueError):
        rag_pipeline.ask("session_a", "   ")
