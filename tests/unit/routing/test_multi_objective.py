from cortexroute.registry import load_model_registry
from cortexroute.routing.features import extract_features
from cortexroute.routing.multi_objective import route_multi_objective
from cortexroute.routing.types import RoutingPreference


def test_multi_objective_preferences() -> None:
    reg = load_model_registry()
    f = extract_features("Explain quicksort complexity")
    speed = route_multi_objective(f, reg, preference=RoutingPreference.SPEED)
    cost = route_multi_objective(f, reg, preference=RoutingPreference.COST)
    balanced = route_multi_objective(f, reg, preference=RoutingPreference.BALANCED)
    assert speed.selected_model is not None
    assert cost.selected_model is not None
    assert balanced.selected_model is not None
    assert "unknowns_not_treated_as_zero=true" in speed.selection_explanation


def test_multi_objective_excludes_unknown_model() -> None:
    reg = load_model_registry()
    f = extract_features("Hello")
    d = route_multi_objective(f, reg, allowed_models=("missing/model",))
    assert d.selected_model is None
    assert d.excluded_candidates[0].excluded_reasons == ("unknown_model",)
