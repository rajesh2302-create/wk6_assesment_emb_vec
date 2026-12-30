import pytest
from fastapi.testclient import TestClient
from app import API_KEY, app

HEADERS = {"X-API-Key": API_KEY}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["model_loaded"] is True


def test_auth_required(client):
    res = client.post("/search", json={"query": "leave"})
    assert res.status_code == 403


def test_upload_docs(client):
    payload = {
        "docs": [
            {"source": "hr.pdf", "page": 1, "section": "Leave", "doc_type": "policy", "text": "24 paid leaves per year."},
            {"source": "it.pdf", "page": 2, "section": "DB", "doc_type": "tech", "text": "PostgreSQL is our main DB."},
        ]
    }
    res = client.post("/documents", json=payload, headers=HEADERS)
    assert res.status_code == 200
    assert res.json()["indexed"] == 2


def test_search_fields(client):
    res = client.post("/search", json={"query": "paid leaves", "top_k": 1}, headers=HEADERS)
    assert res.status_code == 200
    hit = res.json()[0]
    assert set(hit.keys()) == {"source", "page", "section", "score", "text"}
    assert hit["source"] == "hr.pdf"


def test_top_k_validation(client):
    assert client.post("/search", json={"query": "test", "top_k": 0}, headers=HEADERS).status_code == 422
    assert client.post("/search", json={"query": "test", "top_k": 25}, headers=HEADERS).status_code == 422


def test_filters(client):
    res = client.post(
        "/search",
        json={"query": "paid leaves", "doc_type": "tech", "min_score": 0.95},
        headers=HEADERS,
    )
    assert res.status_code == 200
    assert res.json() == []
