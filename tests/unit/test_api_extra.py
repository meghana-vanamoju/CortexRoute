from fastapi.testclient import TestClient

from cortexroute.api.app import create_app
from cortexroute.config import get_settings


def test_api_validation_and_analytics() -> None:
    app = create_app(get_settings())
    with TestClient(app) as c:
        r = c.post("/api/v1/execute", json={"query": "", "strategy": "rule_based"})
        assert r.status_code in {400, 422}
        # run a request then analytics
        c.post(
            "/api/v1/execute",
            json={"query": "Hello", "strategy": "rule_based", "preference": "balanced"},
        )
        a = c.get("/api/v1/analytics/summary")
        assert a.status_code == 200
        assert a.json()["total_requests"] >= 1
        b = c.post("/api/v1/benchmarks/run", json={"queries": ["Hi"], "preference": "balanced"})
        assert b.status_code == 200
        assert "summary" in b.json()


def test_history_pagination() -> None:
    app = create_app(get_settings())
    with TestClient(app) as c:
        for i in range(3):
            c.post(
                "/api/v1/execute",
                json={"query": f"Hello {i}", "strategy": "rule_based", "preference": "balanced"},
            )
        h = c.get("/api/v1/history", params={"limit": 1, "offset": 0})
        assert h.status_code == 200
        assert h.json()["limit"] == 1
        assert len(h.json()["items"]) == 1


def test_benchmark_artifacts_endpoint() -> None:
    app = create_app(get_settings())
    with TestClient(app) as c:
        r = c.get("/api/v1/benchmarks/artifacts")
        assert r.status_code == 200
        assert "items" in r.json()
