import asyncio

from cortexroute.execution.service import RoutingExecutionService
from cortexroute.providers.simulation import SimulationFailure
from cortexroute.routing.types import RoutingPreference, RoutingStrategy


def test_execution_fallback_simulated() -> None:
    svc = RoutingExecutionService()
    # simulated_failure applies to all attempts; fallback history should still be recorded
    res = asyncio.run(
        svc.execute(
            request_id="r1",
            query="Write python code",
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure=SimulationFailure.TIMEOUT,
            max_retries=0,
            max_fallbacks=2,
        )
    )
    assert res.success is False
    assert len(res.attempts) >= 1
    assert isinstance(res.fallback_history, list)


def test_execution_success_simulation() -> None:
    svc = RoutingExecutionService()
    res = asyncio.run(
        svc.execute(
            request_id="r2",
            query="Hello there",
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
        )
    )
    assert res.success is True
    assert res.response_text
