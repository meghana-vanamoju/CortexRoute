from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.providers.factory import ProviderAdapterFactory
from cortexroute.research.harness.policy import HarnessPolicyViolation
from cortexroute.research.harness.runner import ResearchRunner
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)


def _real_manifest() -> ExperimentManifest:
    # Manifest build validates checksum; REAL mode requires authorization.dry_run=false.
    return ExperimentManifest.build(
        experiment_id="exp-real",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="data/research/fixtures/queries.v1.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.REAL,
        authorization=AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=False,
        ),
        limits=ExperimentLimits(
            max_requests=1,
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="1.00",
            timeout_seconds=30.0,
            max_input_chars=100,
            max_output_tokens=64,
            cloud_concurrency=1,
        ),
        random_seed=1,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )


def test_research_runner_still_rejects_real(tmp_path: Path) -> None:
    m = _real_manifest()
    with pytest.raises(HarnessPolicyViolation, match="Real research execution is disabled"):
        ResearchRunner(m, workspace=tmp_path)


def test_provider_factory_live_mode_is_controlled() -> None:
    # Default remains simulation. Live mode is explicit opt-in and cloud providers stay fail-closed.
    from cortexroute.config.settings import Settings
    from cortexroute.domain import PolicyRejectionError
    from cortexroute.providers.factory import LIVE_ALLOWED_PROVIDERS
    from cortexroute.registry.loader import load_model_registry

    settings = Settings()
    factory = ProviderAdapterFactory(registry=load_model_registry(), settings=settings)
    assert settings.execution_mode == "simulation"
    assert ProviderName.SIMULATION in factory._builders
    assert ProviderName.OLLAMA in factory._builders  # builder exists but policy-gated
    assert LIVE_ALLOWED_PROVIDERS == frozenset({ProviderName.OLLAMA})

    # simulation mode blocks real providers
    with pytest.raises(PolicyRejectionError):
        factory.create(ProviderName.OLLAMA, "ollama/qwen2.5:0.5b")

    # live mode allows only approved local provider
    live_factory = ProviderAdapterFactory(
        registry=load_model_registry(), settings=Settings(execution_mode="live")
    )
    with pytest.raises(PolicyRejectionError):
        live_factory.create(ProviderName.GROQ, "groq/openai/gpt-oss-20b")
