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


def test_execution_retry_then_success() -> None:
    svc = RoutingExecutionService()
    plan = (SimulationFailure.TIMEOUT, None)
    res = asyncio.run(
        svc.execute(
            request_id="r-retry-ok",
            query="Hello there",
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure_plan=plan,
            max_retries=1,
            max_fallbacks=2,
        )
    )
    assert res.success is True
    assert len(res.attempts) >= 2
    assert res.attempts[0]["status"] == "failure"
    assert res.attempts[-1]["status"] == "success"


def test_execution_primary_failure_successful_fallback() -> None:
    svc = RoutingExecutionService()
    # first model: provider_error (no retry), second model: success
    plan = (SimulationFailure.PROVIDER_ERROR, None)
    res = asyncio.run(
        svc.execute(
            request_id="r-fallback-ok",
            query="Hello there",
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure_plan=plan,
            max_retries=0,
            max_fallbacks=2,
        )
    )
    assert res.success is True
    assert len(res.fallback_history) >= 1
