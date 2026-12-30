"""Integration tests for NotesGPT FastAPI endpoints (offline, mocked Gemini)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_rag_pipeline, get_rate_limiter, get_vector_store
from app.main import create_app
from app.rag import RAGPipeline
from app.rate_limit import SlidingWindowRateLimiter
from app.vector_store import VectorStore
from tests.conftest import FakeAnswerGenerator, FakeEmbeddingProvider, build_pdf_bytes


@pytest.fixture
def api_client(test_settings):
    """TestClient wired to isolated ephemeral VectorStore and mocked Gemini providers."""
    app = create_app()
    vs = VectorStore(client=None)
    embeddings = FakeEmbeddingProvider()
    generator = FakeAnswerGenerator()
    pipeline = RAGPipeline(
        settings=test_settings,
        vector_store=vs,
        embedding_provider=embeddings,
        answer_generator=generator,
    )
    limiter = SlidingWindowRateLimiter(max_requests=100, window_seconds=60)

    app.dependency_overrides[get_vector_store] = lambda: vs
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    with TestClient(app) as client:
        yield client, vs, generator, limiter


def test_health_endpoint(api_client):
    client, *_ = api_client
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["service"] == "NotesGPT"


def test_upload_list_ask_and_delete_lifecycle(api_client):
    client, *_ = api_client
    headers = {"X-Session-ID": "student_api_1"}
    pdf_bytes = build_pdf_bytes(
        [
            "Reinforcement learning is a learning approach where an agent receives reward signals from an environment.",
            "Supervised learning trains on labeled classification data.",
        ]
    )

    # 1. Upload PDF
    upload_res = client.post(
        "/documents/upload",
        headers=headers,
        files=[("files", ("RL_Unit1.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload_res.status_code == 200
    upload_body = upload_res.json()
    assert upload_body["uploaded_count"] == 1
    assert upload_body["duplicate_count"] == 0
    assert upload_body["failed_count"] == 0
    doc_id = upload_body["results"][0]["document_id"]
    assert doc_id is not None

    # 2. Duplicate upload detected gracefully
    dup_res = client.post(
        "/documents/upload",
        headers=headers,
        files=[("files", ("RL_Unit1_copy.pdf", pdf_bytes, "application/pdf"))],
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["duplicate_count"] == 1

    # 3. List documents
    list_res = client.get("/documents", headers=headers)
    assert list_res.status_code == 200
    list_body = list_res.json()
    assert list_body["count"] == 1
    assert list_body["documents"][0]["file_name"] == "RL_Unit1.pdf"

    # 4. Ask grounded question
    ask_res = client.post(
        "/ask",
        headers=headers,
        json={"question": "What is reinforcement learning agent reward?"},
    )
    assert ask_res.status_code == 200
    ask_body = ask_res.json()
    assert ask_body["grounded"] is True
    assert ask_body["sources"][0]["file_name"] == "RL_Unit1.pdf"
    assert ask_body["sources"][0]["page_number"] == 1

    # 5. Ask unanswerable question
    unans_res = client.post(
        "/ask",
        headers=headers,
        json={"question": "Explain photosynthesis on mars"},
    )
    assert unans_res.status_code == 200
    unans_body = unans_res.json()
    assert unans_body["grounded"] is False
    assert unans_body["answer"] == "Not found in the uploaded notes."
    assert unans_body["sources"] == []

    # 6. Delete document
    del_res = client.delete(f"/documents/{doc_id}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks"] >= 1

    # 7. Deleting missing document returns 404
    missing_res = client.delete(f"/documents/{doc_id}", headers=headers)
    assert missing_res.status_code == 404


def test_upload_rejects_non_pdf_and_blank_pdf(api_client):
    client, *_ = api_client
    headers = {"X-Session-ID": "validation_user"}
    blank_pdf = build_pdf_bytes([""])

    res = client.post(
        "/documents/upload",
        headers=headers,
        files=[
            ("files", ("notes.txt", b"plain text", "text/plain")),
            ("files", ("blank.pdf", blank_pdf, "application/pdf")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["uploaded_count"] == 0
    assert body["failed_count"] == 2
    assert all(item["status"] == "failed" for item in body["results"])


def test_session_isolation_across_api_clients(api_client):
    client, *_ = api_client
    pdf_a = build_pdf_bytes(["Reinforcement learning agent reward policy."])
    pdf_b = build_pdf_bytes(["Supervised learning classification labels."])

    client.post(
        "/documents/upload",
        headers={"X-Session-ID": "alice"},
        files=[("files", ("alice.pdf", pdf_a, "application/pdf"))],
    )
    client.post(
        "/documents/upload",
        headers={"X-Session-ID": "bob"},
        files=[("files", ("bob.pdf", pdf_b, "application/pdf"))],
    )

    alice_docs = client.get("/documents", headers={"X-Session-ID": "alice"}).json()
    assert [d["file_name"] for d in alice_docs["documents"]] == ["alice.pdf"]

    bob_ask = client.post(
        "/ask",
        headers={"X-Session-ID": "bob"},
        json={"question": "What is reinforcement learning agent reward?"},
    ).json()
    assert bob_ask["grounded"] is False
    assert bob_ask["answer"] == "Not found in the uploaded notes."


def test_invalid_session_id_and_empty_question_return_400(api_client):
    client, *_ = api_client

    bad_session = client.get("/documents", headers={"X-Session-ID": "../hack"})
    assert bad_session.status_code == 400

    empty_q = client.post("/ask", json={"question": "   "})
    assert empty_q.status_code == 400


def test_rate_limiting_returns_429(test_settings):
    app = create_app()
    vs = VectorStore(client=None)
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    app.dependency_overrides[get_vector_store] = lambda: vs
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    with TestClient(app) as client:
        assert client.get("/documents", headers={"X-Session-ID": "rl_user"}).status_code == 200
        assert client.get("/documents", headers={"X-Session-ID": "rl_user"}).status_code == 200
        third = client.get("/documents", headers={"X-Session-ID": "rl_user"})
        assert third.status_code == 429
        assert "Retry-After" in third.headers
