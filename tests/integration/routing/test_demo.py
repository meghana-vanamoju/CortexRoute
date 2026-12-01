import asyncio

from cortexroute.routing.demo import run_demo


def test_routing_demo_simulation_integration() -> None:
    out = asyncio.run(
        run_demo("Write a Python function to reverse a string", preference="balanced")
    )
    assert out["selected_decision"]["selected_model"] is not None
    assert out["simulated_result"]["evidence_source"] == "simulated"
    assert out["strategies"]["rule_based"]["routing_strategy"] == "rule_based"
    assert out["strategies"]["ml"]["routing_strategy"] == "ml"
    assert out["ml_info"]["development_only"] is True
    assert "not empirical routing accuracy" in out["note"]
