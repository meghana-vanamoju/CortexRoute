"""Unit tests for invocation-scoped verification authorization."""

from __future__ import annotations

import pytest

from cortexroute.domain import PolicyRejectionError, ProviderName
from cortexroute.verification import (
    ALLOWED_LOCAL_MODELS,
    ALLOWED_LOCAL_PROVIDERS,
    ResourcePolicy,
    VerificationMode,
    VerificationPolicy,
)


def test_default_simulation_policy_does_not_execute() -> None:
    policy = VerificationPolicy.simulation()

    assert policy.mode is VerificationMode.SIMULATION
    assert policy.executes is False
    assert policy.dry_run is False
    assert policy.local_authorized is False


def test_dry_run_policy_does_not_execute() -> None:
    policy = VerificationPolicy.dry_run_for()

    assert policy.mode is VerificationMode.DRY_RUN
    assert policy.executes is False
    assert policy.dry_run is True


def test_local_policy_requires_explicit_authorization() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.LOCAL,
            provider=ProviderName.OLLAMA,
            model_key="ollama/llama3.2:latest",
            resource_policy=ResourcePolicy.for_llama3_2(),
            local_authorized=False,
        )


def test_authorized_local_policy_executes() -> None:
    policy = VerificationPolicy.local_authorized_for("ollama/llama3.2:latest")

    assert policy.mode is VerificationMode.LOCAL
    assert policy.executes is True
    assert policy.local_authorized is True
    assert policy.dry_run is False


def test_cloud_provider_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.GROQ,
            model_key="ollama/llama3.2:latest",
            resource_policy=ResourcePolicy.for_llama3_2(),
        )


def test_wildcard_or_unlisted_model_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.OLLAMA,
            model_key="ollama/*",
            resource_policy=ResourcePolicy.for_llama3_2(),
        )

    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.OLLAMA,
            model_key="ollama/not-registered",
            resource_policy=ResourcePolicy.for_llama3_2(),
        )


def test_resource_policy_mismatch_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.OLLAMA,
            model_key="ollama/llama3.2:latest",
            resource_policy=ResourcePolicy.for_qwen3(),
        )


def test_request_count_must_be_one() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.OLLAMA,
            model_key="ollama/llama3.2:latest",
            resource_policy=ResourcePolicy.for_llama3_2(),
            request_count=2,
        )


def test_synthetic_prompt_must_be_allowlisted() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.OLLAMA,
            model_key="ollama/llama3.2:latest",
            resource_policy=ResourcePolicy.for_llama3_2(),
            synthetic_prompt_id="unrestricted",
        )


def test_resource_policy_hard_bounds() -> None:
    with pytest.raises(PolicyRejectionError):
        ResourcePolicy.for_llama3_2(context_limit=8192)
    with pytest.raises(PolicyRejectionError):
        ResourcePolicy.for_llama3_2(output_limit=1024)
    with pytest.raises(PolicyRejectionError):
        ResourcePolicy.for_llama3_2(timeout_seconds=1000)
    with pytest.raises(PolicyRejectionError):
        ResourcePolicy.for_llama3_2(min_available_ram_bytes=1024)
    with pytest.raises(PolicyRejectionError):
        ResourcePolicy.for_llama3_2(max_swap_growth_bytes=2 * 1024**3)

    stricter = ResourcePolicy.for_llama3_2(context_limit=512, output_limit=16, timeout_seconds=30)
    assert stricter.context_limit == 512
    assert stricter.output_limit == 16


def test_allowed_sets_are_exact() -> None:
    assert ALLOWED_LOCAL_PROVIDERS == {ProviderName.OLLAMA}
    assert ALLOWED_LOCAL_MODELS == {
        "ollama/llama3.2:latest",
        "ollama/qwen3:8b",
    }


def test_validate_rejects_cloud_provider() -> None:
    policy = VerificationPolicy.dry_run_for()
    # Bypass constructor provider validation only for this direct invariant test.
    object.__setattr__(policy, "provider", ProviderName.GROQ)
    with pytest.raises(PolicyRejectionError):
        policy.validate()
