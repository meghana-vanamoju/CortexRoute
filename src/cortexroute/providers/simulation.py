"""Deterministic, offline simulation provider.

No network, credentials, model files, Ollama service, global random state, or
Python's randomized built-in ``hash()`` is used. All provider-like values are
labelled simulated; software timing is measured separately with a monotonic
clock.
"""

from __future__ import annotations

import hashlib
import json
import time
from decimal import Decimal
from enum import StrEnum
from typing import Any

from cortexroute.domain import (
    CostEstimate,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    ModelCapabilities,
    ModelSpec,
    NormalizedResponse,
    ProviderIdentity,
    ProviderName,
    ProviderTiming,
    TokenUsage,
)
from cortexroute.providers.base import AdapterHealth
from cortexroute.providers.errors import ProviderInvocationError, build_error

_PRICE_QUANTUM = Decimal("0.000001")
_THOUSAND = Decimal(1000)


class SimulationFailure(StrEnum):
    """Deterministic injected failure scenarios for offline tests."""

    MISSING_CREDENTIAL = "missing_credential"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    PROVIDER_ERROR = "provider_error"
    INVALID_RESPONSE = "invalid_response"
    SERVED_MODEL_MISMATCH = "served_model_mismatch"
    COST_LIMIT_BREACH = "cost_limit_breach"


_FAILURE_CODES: dict[SimulationFailure, FailureCode] = {
    SimulationFailure.MISSING_CREDENTIAL: FailureCode.MISSING_CREDENTIAL,
    SimulationFailure.TIMEOUT: FailureCode.TIMEOUT,
    SimulationFailure.RATE_LIMITED: FailureCode.RATE_LIMITING,
    SimulationFailure.PROVIDER_ERROR: FailureCode.UNKNOWN_PROVIDER_ERROR,
    SimulationFailure.INVALID_RESPONSE: FailureCode.INVALID_RESPONSE,
    SimulationFailure.SERVED_MODEL_MISMATCH: FailureCode.SERVED_MODEL_MISMATCH,
    SimulationFailure.COST_LIMIT_BREACH: FailureCode.COST_LIMIT_REJECTION,
}


class SimulationProvider:
    """Provider-neutral deterministic adapter for simulation-only execution."""

    def __init__(
        self,
        model: ModelSpec,
        seed: int,
        synthetic_price_per_1k_usd: Decimal | None = None,
        failure_scenario: SimulationFailure | None = None,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("simulation seed must be a non-negative integer")
        if synthetic_price_per_1k_usd is not None:
            if not isinstance(synthetic_price_per_1k_usd, Decimal):
                raise TypeError("synthetic price must be Decimal")
            exponent = synthetic_price_per_1k_usd.as_tuple().exponent
            excessive_precision = isinstance(exponent, int) and abs(exponent) > 6
            if (
                not synthetic_price_per_1k_usd.is_finite()
                or synthetic_price_per_1k_usd < 0
                or excessive_precision
            ):
                raise ValueError("synthetic price is invalid")
        self._model = model
        self._seed = seed
        self._price = synthetic_price_per_1k_usd
        self._failure_scenario = failure_scenario

    @property
    def provider_name(self) -> str:
        return ProviderName.SIMULATION.value

    def health(self) -> AdapterHealth:
        return AdapterHealth(
            configured=True,
            invocation_allowed=True,
            evidence_source=EvidenceSource.SIMULATED,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    async def execute(self, request: ExecutionRequest, model: ModelSpec) -> NormalizedResponse:
        """Return a deterministic simulated response for one bounded request."""

        started = time.perf_counter_ns()
        digest = self._digest(request, model)

        if self._failure_scenario is not None:
            error = build_error(
                _FAILURE_CODES[self._failure_scenario],
                evidence_source=EvidenceSource.SIMULATED,
            )
            raise ProviderInvocationError(error)

        input_tokens = 1 + int.from_bytes(digest[4:6], "big") % 512
        output_limit = min(request.max_output_tokens, 256)
        output_tokens = 1 + int.from_bytes(digest[2:4], "big") % output_limit
        cached_tokens = int.from_bytes(digest[6:8], "big") % input_tokens
        synthetic_latency_ms = float(1 + int.from_bytes(digest[8:10], "big") % 100)
        software_duration_ms = (time.perf_counter_ns() - started) / 1_000_000

        identity = ProviderIdentity(
            provider=ProviderName.SIMULATION,
            requested_model_id=model.provider_model_id,
            served_model_id=model.provider_model_id,
            resolved_model_revision=model.model_revision,
            provider_request_id=f"sim-{digest[:16].hex()}",
        )
        return NormalizedResponse(
            text=f"Simulated response for {model.model_key} ({digest[:12].hex()}).",
            identity=identity,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            finish_reason=FinishReason.STOP,
            timing=ProviderTiming(
                software_duration_ms=software_duration_ms,
                synthetic_provider_latency_ms=synthetic_latency_ms,
                provider_reported_total_ms=None,
                provider_reported_load_ms=None,
                provider_reported_eval_ms=None,
            ),
            evidence_source=EvidenceSource.SIMULATED,
            synthetic_cost=self._synthetic_cost(input_tokens, output_tokens),
        )

    async def aclose(self) -> None:
        """No owned resources to close."""

        return None

    def _digest(self, request: ExecutionRequest, model: ModelSpec) -> bytes:
        payload: list[Any] = [
            self._seed,
            model.model_key,
            model.provider_model_id,
            model.model_revision,
            request.model_key,
            request.temperature,
            request.max_output_tokens,
            request.evidence_source.value,
            [[message.role.value, message.content] for message in request.messages],
        ]
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).digest()

    def _synthetic_cost(self, input_tokens: int, output_tokens: int) -> CostEstimate | None:
        if self._price is None:
            return None
        amount = (
            (Decimal(input_tokens) + Decimal(output_tokens)) * self._price / _THOUSAND
        ).quantize(_PRICE_QUANTUM)
        return CostEstimate(
            amount=amount,
            source="synthetic",
            basis="simulation fixture (not catalog pricing)",
        )
