"""Basic API tests for Module M9.1 (FastAPI).

Run with:
    python -m pytest tests/test_api.py
"""

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_ok() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_documents_returns_list() -> None:
    resp = client.get("/documents")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_query_validation_error_on_missing_question() -> None:
    resp = client.post("/query", json={})
    assert resp.status_code == 422


def test_get_report_returns_markdown() -> None:
    resp = client.get("/reports/APPLE_2015_10K")
    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_id"] == "APPLE_2015_10K"
    assert "Executive Summary" in body["body_markdown"]
