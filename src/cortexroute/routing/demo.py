"""End-to-end routing demo (simulation-only)."""

from __future__ import annotations

import argparse
import asyncio
import json
from decimal import Decimal
from typing import Any

from cortexroute.domain import ConversationMessage, EvidenceSource, ExecutionRequest, MessageRole
from cortexroute.providers.simulation import SimulationProvider
from cortexroute.registry import load_model_registry
from cortexroute.routing.engine import RoutingEngine
from cortexroute.routing.types import RoutingPreference, RoutingStrategy


async def run_demo(
    query: str, preference: str = "balanced", strategy: str = "multi_objective"
) -> dict[str, Any]:
    reg = load_model_registry()
    engine = RoutingEngine(registry=reg)
    pref = RoutingPreference(preference)
    strat = RoutingStrategy(strategy)
    comparison = engine.compare(query, preference=pref)
    selected_decision = (
        comparison.multi_objective
        if strat == RoutingStrategy.MULTI_OBJECTIVE
        else engine.route(query, strategy=strat, preference=pref)
    )

    simulated_result = None
    if selected_decision.selected_model:
        model = reg.get_model(selected_decision.selected_model)
        provider = SimulationProvider(
            model=model, seed=42, synthetic_price_per_1k_usd=Decimal("0.000001")
        )
        req = ExecutionRequest(
            request_id="demo-req-1",
            model_key=selected_decision.selected_model,
            messages=(ConversationMessage(role=MessageRole.USER, content=query),),
            max_output_tokens=128,
            evidence_source=EvidenceSource.SIMULATED,
        )
        resp = await provider.execute(req, model)
        simulated_result = {
            "text": resp.text,
            "finish_reason": resp.finish_reason.value,
            "usage": resp.usage.model_dump(mode="json"),
            "timing": resp.timing.model_dump(mode="json"),
            "evidence_source": resp.evidence_source.value,
            "synthetic_cost": resp.synthetic_cost.model_dump(mode="json")
            if resp.synthetic_cost
            else None,
        }

    return {
        "query": query,
        "preference": pref.value,
        "features": comparison.features.model_dump(mode="json"),
        "strategies": {
            "fixed": comparison.fixed.model_dump(mode="json") if comparison.fixed else None,
            "rule_based": comparison.rule_based.model_dump(mode="json"),
            "ml": comparison.ml.model_dump(mode="json") if comparison.ml else None,
            "multi_objective": comparison.multi_objective.model_dump(mode="json"),
        },
        "selected_strategy": strat.value,
        "selected_decision": selected_decision.model_dump(mode="json"),
        "simulated_result": simulated_result,
        "ml_info": comparison.ml_info,
        "note": (
            "Simulation-only demo. Stage 4B empirical collection pending. "
            "Synthetic/dev-only ML labels/metrics are not empirical routing accuracy."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cortexroute-routing-demo")
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--preference", choices=[p.value for p in RoutingPreference], default="balanced"
    )
    parser.add_argument(
        "--strategy", choices=[s.value for s in RoutingStrategy], default="multi_objective"
    )
    args = parser.parse_args(argv)
    out = asyncio.run(run_demo(args.query, args.preference, args.strategy))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
