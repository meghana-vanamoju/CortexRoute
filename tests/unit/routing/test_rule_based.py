from cortexroute.registry import load_model_registry
from cortexroute.routing.features import extract_features
from cortexroute.routing.rule_based import route_fixed, route_rule_based
from cortexroute.routing.types import RoutingPreference


def test_rule_based_selects_eligible_model() -> None:
    reg = load_model_registry()
    f = extract_features("Write a Python function to sort a list")
    d = route_rule_based(f, reg, preference=RoutingPreference.BALANCED)
    assert d.selected_model in {"ollama/llama3.2:latest", "groq/openai/gpt-oss-20b"}
    assert d.routing_strategy.value == "rule_based"
    assert "synthetic_simulation_metrics_not_empirical" in d.selection_explanation


def test_fixed_model_strategy() -> None:
    reg = load_model_registry()
    f = extract_features("Hello")
    d = route_fixed("ollama/llama3.2:latest", f, reg)
    assert d.routing_strategy.value == "fixed"
    assert d.selected_model == "ollama/llama3.2:latest"


def test_unavailable_model_excluded() -> None:
    reg = load_model_registry()
    f = extract_features("Hello")
    d = route_rule_based(f, reg, allowed_models=("nope/model",))
    assert d.selected_model is None
    assert d.excluded_candidates
