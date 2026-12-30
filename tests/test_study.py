"""Unit and API tests for Phase 3 study features (summarization & quizzes)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.dependencies import (
    get_answer_generator,
    get_quiz_store,
    get_rag_pipeline,
    get_rate_limiter,
    get_vector_store,
)
from app.main import create_app
from app.quiz import QuizStore
from app.rag import RAGPipeline
from app.rate_limit import SlidingWindowRateLimiter
from app.vector_store import VectorStore
from tests.conftest import FakeAnswerGenerator, FakeEmbeddingProvider, build_pdf_bytes


def _make_summary_json() -> str:
    return json.dumps(
        {
            "short_summary": "Reinforcement learning trains an agent via rewards.",
            "important_concepts": ["Markov Decision Process", "Exploration vs Exploitation"],
            "key_definitions": [
                {
                    "term": "Policy",
                    "definition": "A mapping from states to actions.",
                    "page_number": 2,
                },
                {
                    "term": "Hallucinated Page",
                    "definition": "Page 99 does not exist and must be clamped.",
                    "page_number": 99,
                },
            ],
            "revision_points": ["Agent maximizes cumulative discounted reward."],
            "referenced_pages": [1, 2, 999],
        }
    )


def _make_quiz_json(file_name: str = "RL_Notes.pdf") -> str:
    questions = []
    for i in range(1, 6):
        questions.append(
            {
                "question": f"Sample question {i} about reinforcement learning?",
                "options": [
                    {"label": "A", "text": f"Option A for Q{i}"},
                    {"label": "B", "text": f"Option B for Q{i}"},
                    {"label": "C", "text": f"Option C for Q{i}"},
                    {"label": "D", "text": f"Option D for Q{i}"},
                ],
                "correct_option": "B",
                "explanation": f"Grounded explanation for question {i}.",
                "file_name": file_name,
                "page_number": 1 if i <= 3 else 2,
            }
        )
    return json.dumps({"questions": questions})


@pytest.fixture
def study_client(test_settings):
    app = create_app()
    vs = VectorStore(client=None)
    embeddings = FakeEmbeddingProvider()
    generator = FakeAnswerGenerator()
    quiz_store = QuizStore()
    limiter = SlidingWindowRateLimiter(max_requests=100, window_seconds=60)
    pipeline = RAGPipeline(
        settings=test_settings,
        vector_store=vs,
        embedding_provider=embeddings,
        answer_generator=generator,
    )

    app.dependency_overrides[get_vector_store] = lambda: vs
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    app.dependency_overrides[get_answer_generator] = lambda: generator
    app.dependency_overrides[get_quiz_store] = lambda: quiz_store
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    with TestClient(app) as client:
        yield client, generator, quiz_store


def _upload_sample(client: TestClient, session_id: str = "study_user") -> str:
    pdf_bytes = build_pdf_bytes(
        [
            "Reinforcement learning agent interacts with environment for reward.",
            "A policy maps states to actions in a Markov Decision Process.",
        ]
    )
    res = client.post(
        "/documents/upload",
        headers={"X-Session-ID": session_id},
        files=[("files", ("RL_Notes.pdf", pdf_bytes, "application/pdf"))],
    )
    assert res.status_code == 200
    return res.json()["results"][0]["document_id"]


def test_summarize_document_returns_grounded_output_and_clamps_pages(study_client):
    client, generator, _ = study_client
    doc_id = _upload_sample(client)
    generator.response = f"```json\n{_make_summary_json()}\n```"

    res = client.post(
        "/summarize",
        headers={"X-Session-ID": "study_user"},
        json={"document_id": doc_id},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["file_name"] == "RL_Notes.pdf"
    assert body["short_summary"].startswith("Reinforcement learning")
    assert len(body["important_concepts"]) == 2
    assert len(body["revision_points"]) == 1
    # Invalid page 999 must be stripped from sources
    source_pages = [s["page_number"] for s in body["sources"]]
    assert source_pages == [1, 2]
    # Invalid page 99 on definition must fall back to a valid document page
    assert all(d["page_number"] in (1, 2) for d in body["key_definitions"])


def test_summarize_missing_document_returns_404(study_client):
    client, *_ = study_client
    res = client.post(
        "/summarize",
        headers={"X-Session-ID": "study_user"},
        json={"document_id": "nonexistent"},
    )
    assert res.status_code == 404


def test_quiz_generate_hides_answers_and_submit_scores_correctly(study_client):
    client, generator, _ = study_client
    doc_id = _upload_sample(client, session_id="quiz_user")
    generator.response = _make_quiz_json("RL_Notes.pdf")

    gen_res = client.post(
        "/quiz/generate",
        headers={"X-Session-ID": "quiz_user"},
        json={"document_ids": [doc_id]},
    )
    assert gen_res.status_code == 200
    gen_body = gen_res.json()
    assert gen_body["question_count"] == 5
    quiz_id = gen_body["quiz_id"]

    # Answers and explanations MUST NOT be exposed before submission
    for q in gen_body["questions"]:
        assert len(q["options"]) == 4
        assert "correct_option" not in q
        assert "explanation" not in q

    # Submit 3 correct ("B") and 2 incorrect ("A")
    answers = [
        {"question_id": "q1", "selected_option": "B"},
        {"question_id": "q2", "selected_option": "B"},
        {"question_id": "q3", "selected_option": "B"},
        {"question_id": "q4", "selected_option": "A"},
        {"question_id": "q5", "selected_option": "A"},
    ]
    sub_res = client.post(
        "/quiz/submit",
        headers={"X-Session-ID": "quiz_user"},
        json={"quiz_id": quiz_id, "answers": answers},
    )
    assert sub_res.status_code == 200
    sub_body = sub_res.json()
    assert sub_body["score"] == 3
    assert sub_body["total_questions"] == 5
    assert sub_body["percentage"] == 60.0
    assert sub_body["results"][0]["is_correct"] is True
    assert sub_body["results"][3]["is_correct"] is False
    assert sub_body["results"][0]["file_name"] == "RL_Notes.pdf"
    assert sub_body["results"][0]["explanation"] != ""

    # Cross-session access must be blocked (404)
    other_res = client.post(
        "/quiz/submit",
        headers={"X-Session-ID": "other_user"},
        json={"quiz_id": quiz_id, "answers": answers},
    )
    assert other_res.status_code == 404


def test_malformed_llm_json_returns_502(study_client):
    client, generator, _ = study_client
    doc_id = _upload_sample(client, session_id="bad_json_user")
    generator.response = "Sorry, I cannot output JSON today."

    sum_res = client.post(
        "/summarize",
        headers={"X-Session-ID": "bad_json_user"},
        json={"document_id": doc_id},
    )
    assert sum_res.status_code == 502

    quiz_res = client.post(
        "/quiz/generate",
        headers={"X-Session-ID": "bad_json_user"},
        json={"document_ids": [doc_id]},
    )
    assert quiz_res.status_code == 502
