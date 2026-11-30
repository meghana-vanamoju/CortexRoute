"""Invocation-scoped authorization and resource policy for controlled verification.

Phase 1 keeps simulation and dry-run as the default. Local execution requires an
explicit invocation-scoped authorization object; credentials and environment
variables never authorize execution by themselves. Cloud execution is
unconditionally blocked in Phase 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from cortexroute.domain import PolicyRejectionError, ProviderName

ALLOWED_LOCAL_PROVIDERS: frozenset[ProviderName] = frozenset({ProviderName.OLLAMA})
ALLOWED_LOCAL_MODELS: frozenset[str] = frozenset(
    {
        "ollama/llama3.2:latest",
        "ollama/qwen3:8b",
    }
)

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


@dataclass(frozen=True, slots=True)
class VerificationPolicy:
    """Invocation-scoped authorization for one verification attempt."""

    mode: VerificationMode
    provider: ProviderName
    model_key: str
    resource_policy: ResourcePolicy
    local_authorized: bool = False
    dry_run: bool = False
    request_count: int = 1
    synthetic_prompt_id: str = "exact-ok"
    expected_model_digest: str | None = None
    _validated: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.provider not in ALLOWED_LOCAL_PROVIDERS:
            raise PolicyRejectionError.single("provider", "not_allowlisted")
        if self.model_key not in ALLOWED_LOCAL_MODELS:
            raise PolicyRejectionError.single("model_key", "not_allowlisted")
        if self.resource_policy.model_key != self.model_key:
            raise PolicyRejectionError.single("resource_policy", "model_mismatch")
        if self.request_count != 1:
            raise PolicyRejectionError.single("request_count", "must_be_one")
        if self.synthetic_prompt_id != "exact-ok":
            raise PolicyRejectionError.single("synthetic_prompt_id", "not_allowlisted")
        if self.provider is ProviderName.OLLAMA and self.model_key not in ALLOWED_LOCAL_MODELS:
            raise PolicyRejectionError.single("model_key", "not_allowlisted")
        if self.mode is VerificationMode.LOCAL and not self.local_authorized:
            raise PolicyRejectionError.single("local_authorization", "required")
        if self.mode is VerificationMode.DRY_RUN:
            object.__setattr__(self, "dry_run", True)
        if self.mode is VerificationMode.SIMULATION:
            object.__setattr__(self, "local_authorized", False)
            object.__setattr__(self, "dry_run", False)

    @property
    def executes(self) -> bool:
        """Whether this invocation is permitted to perform real inference."""

        return self.mode is VerificationMode.LOCAL and self.local_authorized and not self.dry_run

    @property
    def cloud_blocked(self) -> bool:
        return True

    def validate(self) -> None:
        """Repeat invariant checks for callers that receive a constructed object."""

        if self.provider in {
            ProviderName.GROQ,
            ProviderName.GEMINI,
            ProviderName.OPENROUTER,
        }:
            raise PolicyRejectionError.single("provider", "cloud_blocked_phase_1")
        if self.mode is VerificationMode.LOCAL and not self.local_authorized:
            raise PolicyRejectionError.single("local_authorization", "required")
        if self.request_count != 1:
            raise PolicyRejectionError.single("request_count", "must_be_one")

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
    def dry_run_for(model_key: str = "ollama/llama3.2:latest") -> VerificationPolicy:
        resource_policy = (
            ResourcePolicy.for_qwen3()
            if model_key == "ollama/qwen3:8b"
            else ResourcePolicy.for_llama3_2()
        )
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
            resource_policy = (
                ResourcePolicy.for_qwen3()
                if model_key == "ollama/qwen3:8b"
                else ResourcePolicy.for_llama3_2()
            )
        return VerificationPolicy(
            mode=VerificationMode.LOCAL,
            provider=ProviderName.OLLAMA,
            model_key=model_key,
            resource_policy=resource_policy,
            local_authorized=True,
            dry_run=False,
            expected_model_digest=expected_model_digest,
        )
