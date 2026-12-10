from fastapi.testclient import TestClient

from app import app


def test_health_check():
    assert TestClient(app).get("/health_check").json() == {"status": "ok"}
