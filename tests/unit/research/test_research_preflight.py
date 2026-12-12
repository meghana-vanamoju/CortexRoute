from datetime import UTC, datetime

from cortexroute.domain import ProviderName
from cortexroute.research.harness.preflight import (
    CostBoundKind,
    assess_cost_bound,
)
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)


def _manifest(
    models: tuple[str, ...] = ("ollama/llama3.2:latest",), providers: tuple[str, ...] = ("ollama",)
) -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp-pf",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="data/research/fixtures/queries.v1.jsonl",
        allowed_models=models,
        allowed_providers=tuple(ProviderName(p) for p in providers),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=10,
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        ),
        random_seed=42,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )


def test_groq_cost_bound_unresolved() -> None:
    a = assess_cost_bound(provider=ProviderName.GROQ, model_key="groq/openai/gpt-oss-20b")
    assert a.kind == CostBoundKind.CONSERVATIVE_ENGINEERING_ESTIMATE
    assert a.dispatch_allowed is False
    assert a.details["blocker"] == "groq_requires_authorization_bounded_estimate"


def test_ollama_cost_bound_not_applicable() -> None:
    a = assess_cost_bound(provider=ProviderName.OLLAMA, model_key="ollama/llama3.2:latest")
    assert a.kind == CostBoundKind.NOT_APPLICABLE_LOCAL_API_BILLING
    assert a.dispatch_allowed is False
