from fastapi.testclient import TestClient

from cortexroute.api.app import create_app
from cortexroute.config import get_settings


def test_api_health_and_models() -> None:
    app = create_app(get_settings())
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        r = c.get("/api/v1/models")
        assert r.status_code == 200
        assert "models" in r.json()


def test_api_execute_and_history() -> None:
    app = create_app(get_settings())
    with TestClient(app) as c:
        r = c.post(
            "/api/v1/execute",
            json={"query": "Hello world", "strategy": "rule_based", "preference": "balanced"},
        )
        assert r.status_code == 200
        body = r.json()["result"]
        assert body["status"] in {"success", "failure"}
        h = c.get("/api/v1/history")
        assert h.status_code == 200
        assert h.json()["total"] >= 1
