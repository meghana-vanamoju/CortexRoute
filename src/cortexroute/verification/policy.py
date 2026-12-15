"""Invocation-scoped authorization and resource policy for controlled verification.

Simulation and dry-run remain the default. Local execution requires an explicit
invocation-scoped authorization object; credentials and environment variables
never authorize execution by themselves. Cloud execution (Phase 3A) is limited
to exact allowlisted provider/model pairs, requires an invocation-scoped
``cloud_authorized`` flag plus a credential, trusted pricing, and an explicit
cost ceiling; every other provider and model stays blocked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum

from cortexroute.domain import PolicyRejectionError, ProviderName

ALLOWED_LOCAL_PROVIDERS: frozenset[ProviderName] = frozenset({ProviderName.OLLAMA})
ALLOWED_LOCAL_MODELS: frozenset[str] = frozenset(
    {
        "ollama/llama3.2:latest",
        "ollama/qwen3:8b",
        "ollama/qwen2.5:0.5b",
        "ollama/llama3.2:1b",
        "ollama/qwen2.5:1.5b",
    }
)
ALLOWED_CLOUD_PROVIDERS: frozenset[ProviderName] = frozenset(
    {ProviderName.GROQ, ProviderName.GEMINI, ProviderName.OPENROUTER}
)
ALLOWED_CLOUD_MODELS: frozenset[str] = frozenset(
    {
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3.5-flash-lite",
        "openrouter/google/gemma-4-26b-a4b-it:free",
    }
)
# Exact provider/model pairs. The flat allowlists above are retained for
# reporting, but authorization must never accept a cross-provider pairing.
ALLOWED_CLOUD_PAIRS: frozenset[tuple[ProviderName, str]] = frozenset(
    {
        (ProviderName.GROQ, "groq/openai/gpt-oss-20b"),
        (ProviderName.GEMINI, "gemini/gemini-3.5-flash-lite"),
        (
            ProviderName.OPENROUTER,
            "openrouter/google/gemma-4-26b-a4b-it:free",
        ),
    }
)
# Models whose published price is explicitly zero. A trusted snapshot that
# reports any nonzero price for these models is rejected rather than treated
# as an authorization for paid inference.
ZERO_PRICED_CLOUD_MODELS: frozenset[str] = frozenset({"openrouter/google/gemma-4-26b-a4b-it:free"})

HARD_MAX_CONTEXT_TOKENS = 4096
HARD_MAX_OUTPUT_TOKENS = 256
HARD_MAX_TIMEOUT_SECONDS = 300.0
HARD_MAX_CONCURRENCY = 1
HARD_MAX_REQUESTS = 1
HARD_MIN_AVAILABLE_RAM_BYTES = 1 * 1024**3
HARD_MAX_SWAP_GROWTH_BYTES = 1 * 1024**3


class VerificationLockError(PolicyRejectionError):
    """Another local verification invocation holds the process lock."""


class VerificationMode(StrEnum):
    SIMULATION = "simulation"
    DRY_RUN = "dry_run"
    LOCAL = "local"
    CLOUD = "cloud"


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    """Conservative resource limits with hard upper bounds.

    Values may be made stricter than the defaults, but never more permissive
    than the hard bounds. These limits are engineering safeguards, not measured
    model requirements.
    """

    model_key: str
    context_limit: int
    output_limit: int
    timeout_seconds: float
    min_available_ram_bytes: int
    max_swap_growth_bytes: int
    max_concurrency: int = HARD_MAX_CONCURRENCY
    max_requests: int = HARD_MAX_REQUESTS

    def __post_init__(self) -> None:
        if self.model_key not in ALLOWED_LOCAL_MODELS:
            raise PolicyRejectionError.single("model_key", "not_allowlisted")
        if not 1 <= self.context_limit <= HARD_MAX_CONTEXT_TOKENS:
            raise PolicyRejectionError.single("context_limit", "out_of_bounds")
        if not 1 <= self.output_limit <= HARD_MAX_OUTPUT_TOKENS:
            raise PolicyRejectionError.single("output_limit", "out_of_bounds")
        if not 0 < self.timeout_seconds <= HARD_MAX_TIMEOUT_SECONDS:
            raise PolicyRejectionError.single("timeout_seconds", "out_of_bounds")
        if self.max_concurrency != HARD_MAX_CONCURRENCY:
            raise PolicyRejectionError.single("max_concurrency", "out_of_bounds")
        if self.max_requests != HARD_MAX_REQUESTS:
            raise PolicyRejectionError.single("max_requests", "out_of_bounds")
        if self.min_available_ram_bytes < HARD_MIN_AVAILABLE_RAM_BYTES:
            raise PolicyRejectionError.single("min_available_ram_bytes", "out_of_bounds")
        if not 0 <= self.max_swap_growth_bytes <= HARD_MAX_SWAP_GROWTH_BYTES:
            raise PolicyRejectionError.single("max_swap_growth_bytes", "out_of_bounds")

    @classmethod
    def for_llama3_2(
        cls,
        *,
        context_limit: int = 2048,
        output_limit: int = 64,
        timeout_seconds: float = 120.0,
        min_available_ram_bytes: int = 4 * 1024**3,
        max_swap_growth_bytes: int = 512 * 1024**2,
    ) -> ResourcePolicy:
        return cls(
            model_key="ollama/llama3.2:latest",
            context_limit=context_limit,
            output_limit=output_limit,
            timeout_seconds=timeout_seconds,
            min_available_ram_bytes=min_available_ram_bytes,
            max_swap_growth_bytes=max_swap_growth_bytes,
        )

    @classmethod
    def for_qwen3(
        cls,
        *,
        context_limit: int = 2048,
        output_limit: int = 64,
        timeout_seconds: float = 180.0,
        min_available_ram_bytes: int = 8 * 1024**3,
        max_swap_growth_bytes: int = 512 * 1024**2,
    ) -> ResourcePolicy:
        return cls(
            model_key="ollama/qwen3:8b",
            context_limit=context_limit,
            output_limit=output_limit,
            timeout_seconds=timeout_seconds,
            min_available_ram_bytes=min_available_ram_bytes,
            max_swap_growth_bytes=max_swap_growth_bytes,
        )

    @classmethod
    def for_qwen25_05b(
        cls,
        *,
        context_limit: int = 2048,
        output_limit: int = 64,
        timeout_seconds: float = 120.0,
        min_available_ram_bytes: int = 4 * 1024**3,
        max_swap_growth_bytes: int = 512 * 1024**2,
    ) -> ResourcePolicy:
        return cls(
            model_key="ollama/qwen2.5:0.5b",
            context_limit=context_limit,
            output_limit=output_limit,
            timeout_seconds=timeout_seconds,
            min_available_ram_bytes=min_available_ram_bytes,
            max_swap_growth_bytes=max_swap_growth_bytes,
        )

    @classmethod
    def for_llama32_1b(
        cls,
        *,
        context_limit: int = 2048,
        output_limit: int = 64,
        timeout_seconds: float = 120.0,
        min_available_ram_bytes: int = 4 * 1024**3,
        max_swap_growth_bytes: int = 512 * 1024**2,
    ) -> ResourcePolicy:
        return cls(
            model_key="ollama/llama3.2:1b",
            context_limit=context_limit,
            output_limit=output_limit,
            timeout_seconds=timeout_seconds,
            min_available_ram_bytes=min_available_ram_bytes,
            max_swap_growth_bytes=max_swap_growth_bytes,
        )

    @classmethod
    def for_qwen25_15b(
        cls,
        *,
        context_limit: int = 2048,
        output_limit: int = 64,
        timeout_seconds: float = 180.0,
        min_available_ram_bytes: int = 4 * 1024**3,
        max_swap_growth_bytes: int = 512 * 1024**2,
    ) -> ResourcePolicy:
        return cls(
            model_key="ollama/qwen2.5:1.5b",
            context_limit=context_limit,
            output_limit=output_limit,
            timeout_seconds=timeout_seconds,
            min_available_ram_bytes=min_available_ram_bytes,
            max_swap_growth_bytes=max_swap_growth_bytes,
        )


@dataclass(frozen=True, slots=True)
class VerificationPolicy:
    """Invocation-scoped authorization for one verification attempt."""

    mode: VerificationMode
    provider: ProviderName
    model_key: str
    resource_policy: ResourcePolicy | None = None
    local_authorized: bool = False
    cloud_authorized: bool = False
    cloud_credential_available: bool = False
    dry_run: bool = False
    request_count: int = 1
    synthetic_prompt_id: str = "exact-ok"
    expected_model_digest: str | None = None
    timeout_seconds: float = 30.0
    max_output_tokens: int = 64
    max_input_characters: int = 512
    max_authorized_cost_usd: Decimal = Decimal("0")
    verified_input_price_per_1m_usd: Decimal | None = None
    verified_output_price_per_1m_usd: Decimal | None = None
    pricing_source_url: str | None = None
    pricing_verified_at: datetime | None = None
    _validated: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.request_count != 1:
            raise PolicyRejectionError.single("request_count", "must_be_one")
        if self.synthetic_prompt_id != "exact-ok":
            raise PolicyRejectionError.single("synthetic_prompt_id", "not_allowlisted")
        if self.max_authorized_cost_usd < 0:
            raise PolicyRejectionError.single("max_authorized_cost_usd", "out_of_bounds")

        if self.mode is VerificationMode.SIMULATION:
            # Simulation never executes; authorization flags cannot survive it.
            object.__setattr__(self, "local_authorized", False)
            object.__setattr__(self, "cloud_authorized", False)
            object.__setattr__(self, "dry_run", False)
        elif self.mode is VerificationMode.DRY_RUN:
            object.__setattr__(self, "dry_run", True)
            object.__setattr__(self, "cloud_authorized", False)
        elif self.mode is VerificationMode.LOCAL:
            object.__setattr__(self, "cloud_authorized", False)
            if not self.local_authorized:
                raise PolicyRejectionError.single("local_authorization", "required")
        elif self.mode is VerificationMode.CLOUD:
            object.__setattr__(self, "local_authorized", False)
            if not self.cloud_authorized:
                raise PolicyRejectionError.single("cloud_authorization", "required")
            self._check_cloud_bounds()
            if not self.cloud_credential_available:
                raise PolicyRejectionError.single("cloud_credential", "required")
            self._check_pricing()
        else:
            raise PolicyRejectionError.single("mode", "unsupported")

        self._check_provider_model()

    def _check_cloud_bounds(self) -> None:
        """Cloud-specific hard bounds: one request, <=30s, 512 chars, 64 tokens."""

        if not 0 < self.timeout_seconds <= 30:
            raise PolicyRejectionError.single("timeout_seconds", "out_of_bounds")
        if not 1 <= self.max_output_tokens <= 64:
            raise PolicyRejectionError.single("max_output_tokens", "out_of_bounds")
        if not 1 <= self.max_input_characters <= 512:
            raise PolicyRejectionError.single("max_input_characters", "out_of_bounds")
        if self.max_authorized_cost_usd <= 0:
            raise PolicyRejectionError.single("max_authorized_cost_usd", "must_be_positive")

    def _check_pricing(self) -> None:
        """Trusted pricing must be present, well-formed, and not stale."""

        if (
            self.verified_input_price_per_1m_usd is None
            or self.verified_output_price_per_1m_usd is None
            or self.pricing_source_url is None
            or self.pricing_verified_at is None
        ):
            raise PolicyRejectionError.single("pricing", "unverified")
        if self.verified_input_price_per_1m_usd < 0 or self.verified_output_price_per_1m_usd < 0:
            raise PolicyRejectionError.single("pricing", "invalid")
        if self.model_key in ZERO_PRICED_CLOUD_MODELS and (
            self.verified_input_price_per_1m_usd != 0 or self.verified_output_price_per_1m_usd != 0
        ):
            raise PolicyRejectionError.single("pricing", "nonzero")
        if self.pricing_source_url is None or not self.pricing_source_url.strip():
            raise PolicyRejectionError.single("pricing_source_url", "invalid")
        if self.pricing_verified_at.tzinfo is None:
            raise PolicyRejectionError.single("pricing_verified_at", "invalid")
        if self.pricing_verified_at > datetime.now(UTC):
            raise PolicyRejectionError.single("pricing_verified_at", "future")

    def _check_provider_model(self) -> None:
        """Provider/model pair must be allowlisted for this mode, with a matching policy."""

        local_ok = (
            self.provider in ALLOWED_LOCAL_PROVIDERS and self.model_key in ALLOWED_LOCAL_MODELS
        )
        cloud_ok = (self.provider, self.model_key) in ALLOWED_CLOUD_PAIRS
        if self.mode is VerificationMode.CLOUD:
            if not cloud_ok:
                field = "model_key" if self.provider in ALLOWED_CLOUD_PROVIDERS else "provider"
                raise PolicyRejectionError.single(field, "not_allowlisted")
            if self.resource_policy is not None:
                raise PolicyRejectionError.single("resource_policy", "not_applicable")
            return
        if self.mode is VerificationMode.LOCAL:
            # Real local execution only ever runs a locally allowlisted model.
            if not local_ok:
                field = "model_key" if self.provider in ALLOWED_LOCAL_PROVIDERS else "provider"
                raise PolicyRejectionError.single(field, "not_allowlisted")
        elif not (local_ok or cloud_ok):
            field = "model_key" if self.provider in ALLOWED_LOCAL_PROVIDERS else "provider"
            raise PolicyRejectionError.single(field, "not_allowlisted")
        if self.resource_policy is None:
            if local_ok:
                raise PolicyRejectionError.single("resource_policy", "model_mismatch")
        elif self.resource_policy.model_key != self.model_key:
            raise PolicyRejectionError.single("resource_policy", "model_mismatch")

    @property
    def effective_timeout_seconds(self) -> float:
        """Timeout actually enforced for this invocation."""

        if self.mode is VerificationMode.LOCAL and self.resource_policy is not None:
            return self.resource_policy.timeout_seconds
        return self.timeout_seconds

    @property
    def effective_output_limit(self) -> int:
        """Completion-token ceiling enforced on the response for this invocation."""

        if self.mode is VerificationMode.LOCAL and self.resource_policy is not None:
            return self.resource_policy.output_limit
        return self.max_output_tokens

    @property
    def executes(self) -> bool:
        """Whether this invocation is permitted to perform real inference."""

        if self.mode is VerificationMode.LOCAL:
            return self.local_authorized and not self.dry_run
        if self.mode is VerificationMode.CLOUD:
            return self.cloud_authorized and not self.dry_run
        return False

    def validate(self) -> None:
        """Repeat invariant checks for callers that receive a constructed object."""

        if self.request_count != 1:
            raise PolicyRejectionError.single("request_count", "must_be_one")
        if self.synthetic_prompt_id != "exact-ok":
            raise PolicyRejectionError.single("synthetic_prompt_id", "not_allowlisted")
        if self.mode is VerificationMode.SIMULATION:
            pass
        elif self.mode is VerificationMode.DRY_RUN:
            pass
        elif self.mode is VerificationMode.LOCAL:
            if not self.local_authorized:
                raise PolicyRejectionError.single("local_authorization", "required")
        elif self.mode is VerificationMode.CLOUD:
            if not self.cloud_authorized:
                raise PolicyRejectionError.single("cloud_authorization", "required")
            self._check_cloud_bounds()
            if not self.cloud_credential_available:
                raise PolicyRejectionError.single("cloud_credential", "required")
            self._check_pricing()
        else:
            raise PolicyRejectionError.single("mode", "unsupported")
        self._check_provider_model()

    @staticmethod
    def simulation() -> VerificationPolicy:
        return VerificationPolicy(
            mode=VerificationMode.SIMULATION,
            provider=ProviderName.OLLAMA,
            model_key="ollama/llama3.2:latest",
            resource_policy=ResourcePolicy.for_llama3_2(),
            local_authorized=False,
            dry_run=True,
        )

    @staticmethod
    def _default_local_resource_policy(model_key: str) -> ResourcePolicy:
        if model_key == "ollama/qwen3:8b":
            return ResourcePolicy.for_qwen3()
        if model_key == "ollama/qwen2.5:0.5b":
            return ResourcePolicy.for_qwen25_05b()
        if model_key == "ollama/llama3.2:1b":
            return ResourcePolicy.for_llama32_1b()
        if model_key == "ollama/qwen2.5:1.5b":
            return ResourcePolicy.for_qwen25_15b()
        return ResourcePolicy.for_llama3_2()

    @staticmethod
    def dry_run_for(model_key: str = "ollama/llama3.2:latest") -> VerificationPolicy:
        resource_policy = VerificationPolicy._default_local_resource_policy(model_key)
        return VerificationPolicy(
            mode=VerificationMode.DRY_RUN,
            provider=ProviderName.OLLAMA,
            model_key=model_key,
            resource_policy=resource_policy,
            local_authorized=False,
            dry_run=True,
        )

    @staticmethod
    def local_authorized_for(
        model_key: str,
        *,
        resource_policy: ResourcePolicy | None = None,
        expected_model_digest: str | None = None,
    ) -> VerificationPolicy:
        if resource_policy is None:
            resource_policy = VerificationPolicy._default_local_resource_policy(model_key)
        return VerificationPolicy(
            mode=VerificationMode.LOCAL,
            provider=ProviderName.OLLAMA,
            model_key=model_key,
            resource_policy=resource_policy,
            local_authorized=True,
            dry_run=False,
            expected_model_digest=expected_model_digest,
        )

    @staticmethod
    def cloud_authorized_for(
        model_key: str = "groq/openai/gpt-oss-20b",
        *,
        max_authorized_cost_usd: Decimal = Decimal("0.01"),
        verified_input_price_per_1m_usd: Decimal | None = None,
        verified_output_price_per_1m_usd: Decimal | None = None,
        pricing_source_url: str | None = None,
        pricing_verified_at: datetime | None = None,
        cloud_credential_available: bool = False,
        timeout_seconds: float = 30.0,
        max_output_tokens: int = 64,
        max_input_characters: int = 512,
    ) -> VerificationPolicy:
        return VerificationPolicy(
            mode=VerificationMode.CLOUD,
            provider=ProviderName.GROQ,
            model_key=model_key,
            resource_policy=None,
            cloud_authorized=True,
            cloud_credential_available=cloud_credential_available,
            dry_run=False,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            max_input_characters=max_input_characters,
            max_authorized_cost_usd=max_authorized_cost_usd,
            verified_input_price_per_1m_usd=verified_input_price_per_1m_usd,
            verified_output_price_per_1m_usd=verified_output_price_per_1m_usd,
            pricing_source_url=pricing_source_url,
            pricing_verified_at=pricing_verified_at,
        )
