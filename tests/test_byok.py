"""Tests for BYOK (Bring Your Own Google Gemini API Key) and model fallback."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.dependencies import classify_gemini_error, get_rate_limiter
from app.main import create_app
from app.rate_limit import SlidingWindowRateLimiter


def _make_client():
    app = create_app()
    limiter = SlidingWindowRateLimiter(max_requests=100, window_seconds=60)
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    return TestClient(app)


def test_health_exposes_available_models():
    client = _make_client()
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert isinstance(body["available_models"], list)
    assert len(body["available_models"]) >= 2


def test_validate_key_rejects_non_google_key():
    client = _make_client()
    res = client.post(
        "/validate-key",
        headers={"X-Gemini-API-Key": "sk-proj-not-a-google-key-123456"},
    )
    assert res.status_code == 400
    assert "Google Gemini API keys" in res.json()["detail"]


def test_validate_key_accepts_new_aq_google_key_format():
    client = _make_client()
    fake_aq_key = "AQ.TestFakeGoogleAIStudioKeyFormat123456"

    with patch("app.main.GeminiAnswerGenerator") as mock_gen_cls:
        mock_gen = mock_gen_cls.return_value
        mock_gen.active_model = "gemini-3.5-flash-lite"
        mock_gen.generate.return_value = "OK"

        res = client.post(
            "/validate-key",
            headers={"X-Gemini-API-Key": fake_aq_key, "X-Gemini-Model": "auto"},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["valid"] is True
    assert body["active_model"] == "gemini-3.5-flash-lite"


def test_validate_key_returns_valid_true_when_gemini_succeeds():
    client = _make_client()
    fake_key = "AIzaSyTestFakeGoogleKeyForUnitTest1234"

    with patch("app.main.GeminiAnswerGenerator") as mock_gen_cls:
        mock_gen = mock_gen_cls.return_value
        mock_gen.active_model = "gemini-3.5-flash-lite"
        mock_gen.generate.return_value = "OK"

        res = client.post(
            "/validate-key",
            headers={"X-Gemini-API-Key": fake_key, "X-Gemini-Model": "auto"},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["valid"] is True
    assert body["active_model"] == "gemini-3.5-flash-lite"


def test_validate_key_returns_valid_false_on_rejected_key():
    client = _make_client()
    fake_key = "AIzaSyInvalidKeyForUnitTesting12345678"

    with patch("app.main.GeminiAnswerGenerator") as mock_gen_cls:
        mock_gen_cls.return_value.generate.side_effect = RuntimeError("API_KEY_INVALID")

        res = client.post(
            "/validate-key",
            headers={"X-Gemini-API-Key": fake_key},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["valid"] is False
    assert "rejected" in body["message"].lower()


def test_classify_gemini_error_maps_auth_and_quota():
    code_auth, _ = classify_gemini_error(RuntimeError("401 UNAUTHENTICATED: API key not valid"))
    assert code_auth == 401

    code_quota, _ = classify_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded"))
    assert code_quota == 429

    code_model, _ = classify_gemini_error(RuntimeError("404 NOT_FOUND: model no longer available"))
    assert code_model == 502
