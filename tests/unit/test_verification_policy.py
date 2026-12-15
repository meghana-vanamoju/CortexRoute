"""Unit tests for invocation-scoped verification authorization."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from cortexroute.domain import PolicyRejectionError, ProviderName
from cortexroute.verification import (
    ALLOWED_CLOUD_MODELS,
    ALLOWED_CLOUD_PROVIDERS,
    ALLOWED_LOCAL_MODELS,
    ALLOWED_LOCAL_PROVIDERS,
    ResourcePolicy,
    VerificationMode,
    VerificationPolicy,
)
from cortexroute.verification.policy import (
    HARD_MAX_CONCURRENCY,
    HARD_MAX_REQUESTS,
    HARD_MAX_SWAP_GROWTH_BYTES,
    HARD_MIN_AVAILABLE_RAM_BYTES,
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
        # Owner-authorized lightweight cohort (2026-12-15 scope revision).
        "ollama/qwen2.5:0.5b",
        "ollama/llama3.2:1b",
        "ollama/qwen2.5:1.5b",
    }


@pytest.mark.parametrize(
    "model_key,factory",
    [
        ("ollama/qwen2.5:0.5b", ResourcePolicy.for_qwen25_05b),
        ("ollama/llama3.2:1b", ResourcePolicy.for_llama32_1b),
        ("ollama/qwen2.5:1.5b", ResourcePolicy.for_qwen25_15b),
    ],
)
def test_lightweight_resource_policies_within_safeguards(model_key: str, factory: object) -> None:
    policy = factory()  # type: ignore[operator]
    assert policy.model_key == model_key
    assert policy.min_available_ram_bytes >= HARD_MIN_AVAILABLE_RAM_BYTES
    assert policy.max_swap_growth_bytes <= HARD_MAX_SWAP_GROWTH_BYTES
    assert policy.max_concurrency == HARD_MAX_CONCURRENCY
    assert policy.max_requests == HARD_MAX_REQUESTS
    assert VerificationPolicy.dry_run_for(model_key).model_key == model_key
    assert VerificationPolicy.local_authorized_for(model_key).model_key == model_key


def test_validate_rejects_cloud_provider() -> None:
    policy = VerificationPolicy.dry_run_for()
    # Bypass constructor provider validation only for this direct invariant test.
    object.__setattr__(policy, "provider", ProviderName.GROQ)
    with pytest.raises(PolicyRejectionError):
        policy.validate()


# --- Phase 3A: controlled Groq cloud inference policy ----------------------

_PRICING_URL = "https://groq.com/pricing"
_PRICING_AT = datetime(2026, 1, 15, tzinfo=UTC)


def _cloud_policy(**overrides: object) -> VerificationPolicy:
    kwargs: dict[str, object] = {
        "cloud_credential_available": True,
        "verified_input_price_per_1m_usd": Decimal("0.075"),
        "verified_output_price_per_1m_usd": Decimal("0.30"),
        "pricing_source_url": _PRICING_URL,
        "pricing_verified_at": _PRICING_AT,
        "max_authorized_cost_usd": Decimal("0.01"),
    }
    kwargs.update(overrides)
    return VerificationPolicy.cloud_authorized_for(**kwargs)  # type: ignore[arg-type]


def test_cloud_allowlists_are_exact() -> None:
    assert ALLOWED_CLOUD_PROVIDERS == {
        ProviderName.GROQ,
        ProviderName.GEMINI,
        ProviderName.OPENROUTER,
    }
    assert ALLOWED_CLOUD_MODELS == {
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3.5-flash-lite",
        "openrouter/google/gemma-4-26b-a4b-it:free",
    }


def test_cloud_policy_requires_invocation_authorization() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        VerificationPolicy(
            mode=VerificationMode.CLOUD,
            provider=ProviderName.GROQ,
            model_key="groq/openai/gpt-oss-20b",
            cloud_authorized=False,
            cloud_credential_available=True,
            max_authorized_cost_usd=Decimal("0.01"),
            verified_input_price_per_1m_usd=Decimal("0.075"),
            verified_output_price_per_1m_usd=Decimal("0.30"),
            pricing_source_url=_PRICING_URL,
            pricing_verified_at=_PRICING_AT,
        )
    assert excinfo.value.issues[0].field == "cloud_authorization"


def test_cloud_policy_requires_credential() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(cloud_credential_available=False)
    assert excinfo.value.issues[0].field == "cloud_credential"


def test_cloud_policy_forces_local_authorization_off() -> None:
    policy = VerificationPolicy(
        mode=VerificationMode.CLOUD,
        provider=ProviderName.GROQ,
        model_key="groq/openai/gpt-oss-20b",
        cloud_authorized=True,
        local_authorized=True,
        cloud_credential_available=True,
        max_authorized_cost_usd=Decimal("0.01"),
        verified_input_price_per_1m_usd=Decimal("0.075"),
        verified_output_price_per_1m_usd=Decimal("0.30"),
        pricing_source_url=_PRICING_URL,
        pricing_verified_at=_PRICING_AT,
    )
    assert policy.local_authorized is False
    assert policy.executes is True


def test_simulation_forces_cloud_authorization_off() -> None:
    policy = VerificationPolicy(
        mode=VerificationMode.SIMULATION,
        provider=ProviderName.OLLAMA,
        model_key="ollama/llama3.2:latest",
        resource_policy=ResourcePolicy.for_llama3_2(),
        cloud_authorized=True,
        local_authorized=True,
        dry_run=True,
    )
    assert policy.cloud_authorized is False
    assert policy.local_authorized is False
    assert policy.dry_run is False
    assert policy.executes is False


def test_dry_run_forces_cloud_authorization_off() -> None:
    policy = VerificationPolicy(
        mode=VerificationMode.DRY_RUN,
        provider=ProviderName.OLLAMA,
        model_key="ollama/llama3.2:latest",
        resource_policy=ResourcePolicy.for_llama3_2(),
        cloud_authorized=True,
        local_authorized=True,
    )
    assert policy.cloud_authorized is False
    assert policy.executes is False


def test_cloud_model_dry_run_needs_no_credential() -> None:
    # Dry-run of the cloud model must be possible without any credential.
    policy = VerificationPolicy(
        mode=VerificationMode.DRY_RUN,
        provider=ProviderName.GROQ,
        model_key="groq/openai/gpt-oss-20b",
        cloud_credential_available=False,
        max_authorized_cost_usd=Decimal("0"),
    )
    assert policy.mode is VerificationMode.DRY_RUN
    assert policy.executes is False
    assert policy.cloud_authorized is False


def test_cloud_provider_rejected_in_local_mode() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        VerificationPolicy(
            mode=VerificationMode.LOCAL,
            provider=ProviderName.GROQ,
            model_key="groq/openai/gpt-oss-20b",
            local_authorized=True,
        )
    assert excinfo.value.issues[0].field == "provider"


def test_unlisted_cloud_model_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(model_key="groq/llama-3.3-70b-versatile")
    assert excinfo.value.issues[0].field == "model_key"


def test_non_groq_cloud_provider_is_rejected() -> None:
    for provider in (ProviderName.OLLAMA, ProviderName.SIMULATION):
        with pytest.raises(PolicyRejectionError) as excinfo:
            VerificationPolicy(
                mode=VerificationMode.CLOUD,
                provider=provider,
                model_key="groq/openai/gpt-oss-20b",
                cloud_authorized=True,
                cloud_credential_available=True,
                max_authorized_cost_usd=Decimal("0.01"),
                verified_input_price_per_1m_usd=Decimal("0.075"),
                verified_output_price_per_1m_usd=Decimal("0.30"),
                pricing_source_url=_PRICING_URL,
                pricing_verified_at=_PRICING_AT,
            )
        assert excinfo.value.issues[0].field == "provider"


def test_cloud_resource_policy_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        VerificationPolicy(
            mode=VerificationMode.CLOUD,
            provider=ProviderName.GROQ,
            model_key="groq/openai/gpt-oss-20b",
            cloud_authorized=True,
            cloud_credential_available=True,
            resource_policy=ResourcePolicy.for_llama3_2(),
            max_authorized_cost_usd=Decimal("0.01"),
            verified_input_price_per_1m_usd=Decimal("0.075"),
            verified_output_price_per_1m_usd=Decimal("0.30"),
            pricing_source_url=_PRICING_URL,
            pricing_verified_at=_PRICING_AT,
        )
    assert excinfo.value.issues[0].field == "resource_policy"


def test_cloud_missing_pricing_is_rejected() -> None:
    for field in (
        "verified_input_price_per_1m_usd",
        "verified_output_price_per_1m_usd",
        "pricing_source_url",
        "pricing_verified_at",
    ):
        with pytest.raises(PolicyRejectionError) as excinfo:
            _cloud_policy(**{field: None})
        assert excinfo.value.issues[0].field == "pricing"


def test_cloud_negative_price_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(verified_input_price_per_1m_usd=Decimal("-0.01"))
    assert excinfo.value.issues[0].field == "pricing"


def test_cloud_blank_pricing_url_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(pricing_source_url="   ")
    assert excinfo.value.issues[0].field == "pricing_source_url"


def test_cloud_naive_pricing_timestamp_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(pricing_verified_at=datetime(2026, 1, 15))
    assert excinfo.value.issues[0].field == "pricing_verified_at"


def test_cloud_future_pricing_timestamp_is_rejected() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(pricing_verified_at=datetime.now(UTC).replace(year=2031))
    assert excinfo.value.issues[0].field == "pricing_verified_at"


def test_cloud_stale_policy_timestamp_still_requires_tz_and_past() -> None:
    policy = _cloud_policy(pricing_verified_at=datetime(2020, 1, 1, tzinfo=UTC))
    assert policy.pricing_verified_at is not None


def test_cloud_timeout_bound() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(timeout_seconds=30.1)
    assert excinfo.value.issues[0].field == "timeout_seconds"
    with pytest.raises(PolicyRejectionError):
        _cloud_policy(timeout_seconds=0)


def test_cloud_output_token_bound() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(max_output_tokens=65)
    assert excinfo.value.issues[0].field == "max_output_tokens"
    with pytest.raises(PolicyRejectionError):
        _cloud_policy(max_output_tokens=0)


def test_cloud_input_character_bound() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(max_input_characters=513)
    assert excinfo.value.issues[0].field == "max_input_characters"
    with pytest.raises(PolicyRejectionError):
        _cloud_policy(max_input_characters=0)


def test_cloud_cost_ceiling_must_be_positive() -> None:
    with pytest.raises(PolicyRejectionError) as excinfo:
        _cloud_policy(max_authorized_cost_usd=Decimal("0"))
    assert excinfo.value.issues[0].field == "max_authorized_cost_usd"
    with pytest.raises(PolicyRejectionError):
        _cloud_policy(max_authorized_cost_usd=Decimal("-0.01"))


def test_cloud_effective_bounds_come_from_cloud_fields() -> None:
    policy = _cloud_policy(timeout_seconds=15, max_output_tokens=32)
    assert policy.effective_timeout_seconds == 15
    assert policy.effective_output_limit == 32


def test_local_effective_bounds_come_from_resource_policy() -> None:
    policy = VerificationPolicy.local_authorized_for("ollama/llama3.2:latest")
    assert policy.resource_policy is not None
    assert policy.effective_timeout_seconds == policy.resource_policy.timeout_seconds
    assert policy.effective_output_limit == policy.resource_policy.output_limit


def test_validate_rechecks_cloud_invariants() -> None:
    policy = _cloud_policy()
    policy.validate()

    object.__setattr__(policy, "cloud_authorized", False)
    with pytest.raises(PolicyRejectionError) as excinfo:
        policy.validate()
    assert excinfo.value.issues[0].field == "cloud_authorization"
    object.__setattr__(policy, "cloud_authorized", True)

    object.__setattr__(policy, "cloud_credential_available", False)
    with pytest.raises(PolicyRejectionError) as excinfo:
        policy.validate()
    assert excinfo.value.issues[0].field == "cloud_credential"
    object.__setattr__(policy, "cloud_credential_available", True)

    object.__setattr__(policy, "timeout_seconds", 60)
    with pytest.raises(PolicyRejectionError) as excinfo:
        policy.validate()
    assert excinfo.value.issues[0].field == "timeout_seconds"
    object.__setattr__(policy, "timeout_seconds", 30)

    object.__setattr__(policy, "verified_input_price_per_1m_usd", None)
    with pytest.raises(PolicyRejectionError) as excinfo:
        policy.validate()
    assert excinfo.value.issues[0].field == "pricing"


def test_cloud_credential_flag_never_carries_a_secret() -> None:
    policy = _cloud_policy()
    assert policy.cloud_credential_available is True
    for field_name in policy.__dataclass_fields__:
        value = getattr(policy, field_name)
        assert not isinstance(value, str) or "gsk_" not in value
