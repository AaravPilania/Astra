from fastapi.testclient import TestClient

from astra.backend.app import create_app


def test_api_health():
    app = create_app()
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
