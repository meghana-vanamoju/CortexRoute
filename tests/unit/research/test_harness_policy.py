from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from cortexroute.research.harness.policy import (
    HarnessPolicyViolation,
    validate_execution_mode_allowed,
    validate_manifest_allowlist,
)
from cortexroute.research.harness.runner import ResearchRunner
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)


def _manifest(mode: EvidenceMode = EvidenceMode.SIMULATION, **kw: Any) -> ExperimentManifest:
    base = dict(
        experiment_id="exp1",
        git_commit="abc1234",
        dataset_version="fixture-v1",
        query_manifest_ref="data/research/fixtures/benchmark-queries.v1.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=("ollama",),
        execution_mode=mode,
        authorization=AuthorizationScope(
            approval_id="A1",
            approver="r",
            scope="test",
            expires_at_utc=datetime(2026, 12, 31, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=2,
            max_estimated_cost_usd_per_request="1",
            max_estimated_cost_usd_aggregate="1",
            timeout_seconds=30,
            max_input_chars=1000,
            max_output_tokens=128,
        ),
        random_seed=1,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )
    base.update(kw)
    return ExperimentManifest.build(**base)


def test_real_mode_blocked(tmp_path: Path) -> None:
    m = _manifest(mode=EvidenceMode.SIMULATION)
    real_obj = m.__class__.model_construct(
        **{**m.model_dump(), "execution_mode": EvidenceMode.REAL}
    )
    with pytest.raises(HarnessPolicyViolation):
        validate_execution_mode_allowed(real_obj)


def test_unauthorized_model_blocked() -> None:
    m = _manifest()
    bad = m.__class__.model_construct(**{**m.model_dump(), "allowed_models": ("gpt-5",)})
    with pytest.raises(HarnessPolicyViolation):
        validate_manifest_allowlist(bad)


def test_budget_exhaustion(tmp_path: Path) -> None:
    m = _manifest()
    runner = ResearchRunner(m, workspace=tmp_path)
    runner.run_simulation(
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        config_hash="cfg",
        input_text="hi",
    )
    runner.run_simulation(
        query_id="q2",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        config_hash="cfg",
        input_text="hi",
    )
    with pytest.raises(HarnessPolicyViolation):
        runner.run_simulation(
            query_id="q3",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            config_hash="cfg",
            input_text="hi",
        )


def test_duplicate_dispatch_prevented(tmp_path: Path) -> None:
    m = _manifest()
    runner = ResearchRunner(m, workspace=tmp_path)
    runner.run_simulation(
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        config_hash="cfg",
        input_text="hi",
    )
    with pytest.raises(HarnessPolicyViolation):
        runner.run_simulation(
            query_id="q1",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            config_hash="cfg",
            input_text="hi",
        )
