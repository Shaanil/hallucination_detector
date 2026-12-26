import pytest


fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.main import app
from api.security import SlidingWindowRateLimiter


def test_health_and_metrics_endpoints():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_verify_requires_api_key_when_configured(monkeypatch):
    monkeypatch.setenv("HALLUCINATION_API_KEY", "test-key")
    client = TestClient(app)
    payload = {"source": "The sky is blue.", "answer": "The sky is blue."}
    assert client.post("/verify", json=payload).status_code == 401
    assert client.post("/verify", json=payload, headers={"X-API-Key": "test-key"}).status_code == 200


def test_verify_rate_limits(monkeypatch):
    monkeypatch.delenv("HALLUCINATION_API_KEY", raising=False)
    import api.main as main_module

    monkeypatch.setattr(main_module, "rate_limiter", SlidingWindowRateLimiter(limit=1, window_seconds=60))
    client = TestClient(app)
    payload = {"source": "The sky is blue.", "answer": "The sky is blue."}
    assert client.post("/verify", json=payload).status_code == 200
    assert client.post("/verify", json=payload).status_code == 429
