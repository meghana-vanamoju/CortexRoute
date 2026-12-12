# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import socket
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.harness.manifest_binding import ExperimentInputBinding
from cortexroute.research.harness.preflight import (
    CostBoundKind,
    assess_cost_bound,
    run_offline_preflight,
)
from cortexroute.research.schemas.manifest import ExperimentManifest


def test_wp5_ollama_local_billing_not_applicable() -> None:
    a = assess_cost_bound(provider=ProviderName.OLLAMA, model_key="ollama/llama3.2:latest")
    assert a.kind == CostBoundKind.NOT_APPLICABLE_LOCAL_API_BILLING
    assert a.dispatch_allowed is False


def test_wp5_groq_fail_closed() -> None:
    a = assess_cost_bound(provider=ProviderName.GROQ, model_key="groq/openai/gpt-oss-20b")
    assert a.kind == CostBoundKind.CONSERVATIVE_ENGINEERING_ESTIMATE
    assert a.dispatch_allowed is False
    assert a.details["blocker"] == "groq_requires_authorization_bounded_estimate"


def test_wp5_deferred_models_not_dispatchable() -> None:
    for provider, model in [
        (ProviderName.GEMINI, "gemini/gemini-3.5-flash-lite"),
        (ProviderName.OPENROUTER, "openrouter/google/gemma-4-26b-a4b-it:free"),
    ]:
        a = assess_cost_bound(provider=provider, model_key=model)
        assert a.dispatch_allowed is False


def test_wp5_preflight_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # minimal invalid run still must not touch network
    def deny_connect(self, address):
        raise AssertionError(f"network: {address}")

    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    m = ExperimentManifest.build(
        experiment_id="exp-q3",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode="simulation",
        authorization={
            "approval_id": "appr-1",
            "approver": "owner",
            "scope": "offline-test",
            "expires_at_utc": "2030-01-01T00:00:00+00:00",
            "dry_run": True,
        },
        limits={
            "max_requests": 1,
            "max_requests_per_model": {"ollama/llama3.2:latest": 1},
            "max_estimated_cost_usd_per_request": "1.00",
            "max_estimated_cost_usd_aggregate": "1.00",
            "timeout_seconds": 30.0,
            "max_input_chars": 4000,
            "max_output_tokens": 256,
            "cloud_concurrency": 1,
        },
        random_seed=42,
        repetitions=1,
        environment_policy={},
        created_at_utc="2026-01-01T00:00:00+00:00",
        status="planned",
    )
    # binding will be invalid/missing files - that's ok, preflight should still not network
    b = ExperimentInputBinding.model_construct(
        experiment_id="exp-q3",
        manifest_sha256=m.checksum_sha256,
        query_dataset_path="q.jsonl",
        query_dataset_sha256="0" * 64,
        query_dataset_canonical_sha256="0" * 64,
        annotation_dataset_path="a.jsonl",
        annotation_dataset_sha256="0" * 64,
        annotation_dataset_canonical_sha256="0" * 64,
        dataset_provenance={
            "declared_source_type": "synthetic_fixture",
            "human_authored": False,
            "synthetic_fixture": True,
        },
        provider_model_pairs=("ollama/llama3.2:latest",),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="1.00",
        git_revision="abc1234",
        created_at_utc="2026-01-01T00:00:00+00:00",
        checksum_sha256="0" * 64,
        schema_version="1.0",
        binding_id="b1",
    )
    ev = tmp_path / "ev"
    ev.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    r = run_offline_preflight(
        manifest=m,
        binding=b,
        authorization=None,
        dataset_base_dir=tmp_path,
        evidence_root=ev,
        repo_root=repo,
    )
    assert isinstance(r.ok, bool)
