from cortexroute.storage import SQLiteStore


def test_storage_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = SQLiteStore(tmp_path / "t.db")
    store.record_request(
        {
            "request_id": "r1",
            "created_at_utc": "2026-01-01T00:00:00Z",
            "query_length": 10,
            "routing_strategy": "rule_based",
            "routing_preference": "balanced",
            "selected_model": "ollama/llama3.2:latest",
            "selected_provider": "ollama",
            "execution_mode": "simulation",
            "evidence_source": "simulated",
            "status": "success",
            "success": True,
            "latency_ms": 10.0,
            "estimated_cost_usd": "0.000001",
            "input_tokens": 1,
            "output_tokens": 2,
            "error_code": None,
            "fallback_count": 0,
            "feature_summary": {"word_count": 2},
            "decision_summary": {"selected_model": "ollama/llama3.2:latest"},
            "attempts": [],
        }
    )
    got = store.get_request("r1")
    assert got is not None
    assert got["success"] is True
    hist = store.list_history(limit=10, offset=0)
    assert hist["total"] == 1
    summary = store.analytics_summary()
    assert summary["total_requests"] == 1
    store.close()
