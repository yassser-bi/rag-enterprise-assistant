import pytest
from fastapi.testclient import TestClient

from app import api
from app.config import get_settings
from tests.conftest import DATA_DIR


@pytest.fixture
def client(pipeline):
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    api.app.dependency_overrides[get_settings] = lambda: pipeline.settings
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_and_ask(client):
    path = DATA_DIR / "politique_teletravail.md"
    r = client.post("/ingest", files={"file": (path.name, path.read_bytes(), "text/markdown")})
    assert r.status_code == 200 and r.json()["chunks_indexed"] > 0

    r = client.post("/ask", json={"question": "Combien de jours de télétravail ?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] and body["sources"]
    assert body["sources"][0]["source"] == "politique_teletravail.md"


def test_reject_bad_format(client):
    r = client.post("/ingest", files={"file": ("virus.exe", b"x", "application/octet-stream")})
    assert r.status_code == 415


def test_question_validation(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422


def test_api_key_required(client, pipeline):
    pipeline.settings.api_key = "secret"
    assert client.post("/ask", json={"question": "télétravail ?"}).status_code == 401
    ok = client.post("/ask", json={"question": "télétravail ?"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
