import asyncio
import sqlite3

from fastapi.testclient import TestClient

from cortexroute.api.app import create_app
from cortexroute.config import get_settings
from cortexroute.config.settings import ConfigurationError, Settings
from cortexroute.execution.service import RoutingExecutionService
from cortexroute.routing.types import RoutingPreference, RoutingStrategy
from cortexroute.storage import SQLiteStore


def test_deadline_enforcement() -> None:
    svc = RoutingExecutionService()
    res = asyncio.run(
        svc.execute(
            request_id="r-deadline",
            query="Hello",
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            deadline_seconds=0.000001,
        )
    )
    assert res.success is False
    assert (
        any(a.get("error_code") == "deadline_exceeded" for a in res.attempts)
        or res.error_code == "deadline_exceeded"
    )


def test_live_mode_requires_explicit_opt_in() -> None:
    # Default remains simulation; live is explicit opt-in and still policy-gated.
    default = Settings()
    assert default.execution_mode == "simulation"

    live = Settings(execution_mode="live")
    assert live.execution_mode == "live"

    # Unsupported mode remains rejected.
    try:
        Settings(execution_mode="offline_replay")
        raise AssertionError("offline_replay should be rejected")
    except ConfigurationError:
        pass


def test_privacy_safe_persistence(tmp_path) -> None:  # type: ignore[no-untyped-def]
    db = tmp_path / "t.db"
    store = SQLiteStore(db)
    svc = RoutingExecutionService(store=store)
    asyncio.run(
        svc.execute(
            request_id="r-priv",
            query="SECRET PROMPT SHOULD NOT BE STORED",
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
        )
    )
    con = sqlite3.connect(db)
    rows = con.execute("PRAGMA table_info(requests)").fetchall()
    cols = [r[1] for r in rows]
    assert "query_text" not in cols
    assert "response_text" not in cols
    blob = " ".join(str(x) for x in con.execute("SELECT * FROM requests").fetchall())
    assert "SECRET PROMPT SHOULD NOT BE STORED" not in blob
    con.close()
    store.close()


def test_benchmark_limit_validation() -> None:
    app = create_app(get_settings())
    with TestClient(app) as c:
        r = c.post("/api/v1/benchmarks/run", json={"queries": ["q"] * 11, "preference": "balanced"})
        assert r.status_code == 422


def test_dashboard_basic_import() -> None:
    from cortexroute.dashboard.app import PAGES

    assert len(PAGES) == 7
