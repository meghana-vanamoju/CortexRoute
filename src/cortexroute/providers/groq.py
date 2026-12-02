"""Groq OpenAI-compatible chat completion adapter.

The documented endpoint is
``POST https://api.groq.com/openai/v1/chat/completions`` with bearer
authentication. Stage 3A tests inject an HTTPX ``MockTransport`` client; this
adapter performs no live inference, entitlement check, pricing lookup, or
quota verification.
"""

from __future__ import annotations

import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any, NoReturn

import httpx
from pydantic import SecretStr, ValidationError

from cortexroute.domain import (
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    ModelCapabilities,
    ModelSpec,
    NormalizedResponse,
    ProviderIdentity,
    ProviderName,
    ProviderSpec,
    ProviderTiming,
    TokenUsage,
)
from cortexroute.providers.base import AdapterHealth
from cortexroute.providers.errors import ProviderInvocationError, build_error
from cortexroute.providers.http_utils import (
    create_managed_client,
    extract_provider_request_id,
    failure_code_for_status,
    parse_json_response,
)
from cortexroute.registry import load_model_registry

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1/"
_CHAT_PATH = "chat/completions"
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:/-]{1,160}$")
_FINISH_REASONS = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
    "content_filter": FinishReason.CONTENT_FILTER,
}
_ERROR_CODES = {
    "invalid_request_error": FailureCode.INVALID_REQUEST,
    "invalid_api_key": FailureCode.INVALID_CREDENTIAL,
    "permission_denied": FailureCode.PERMISSION_DENIED,
    "model_not_found": FailureCode.UNKNOWN_MODEL,
    "rate_limit_exceeded": FailureCode.RATE_LIMITING,
    "insufficient_quota": FailureCode.QUOTA_EXHAUSTION,
    "service_unavailable": FailureCode.PROVIDER_UNAVAILABLE,
    "internal_error": FailureCode.PROVIDER_UNAVAILABLE,
}


class GroqProvider:
    """Provider-neutral adapter over Groq's documented chat endpoint."""

    def __init__(
        self,
        model: ModelSpec,
        api_key: SecretStr | None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        *,
        client: httpx.AsyncClient | None = None,
        provider_spec: ProviderSpec | None = None,
        evidence_source: EvidenceSource = EvidenceSource.MOCK_VERIFIED,
    ) -> None:
        if model.provider is not ProviderName.GROQ:
            self._reject(FailureCode.INVALID_REQUEST)
        if api_key is None or not api_key.get_secret_value().strip():
            self._reject(FailureCode.MISSING_CREDENTIAL)
        self._api_key = api_key
        self._model = model
        self._evidence_source = evidence_source
        self._spec = provider_spec or load_model_registry().get_provider(ProviderName.GROQ)
        self._managed = create_managed_client(
            self._spec,
            base_url or DEFAULT_GROQ_BASE_URL,
            timeout_seconds,
            client=client,
        )

    @property
    def provider_name(self) -> str:
        return ProviderName.GROQ.value

    def health(self) -> AdapterHealth:
        return AdapterHealth(
            configured=True,
            invocation_allowed=False,
            evidence_source=EvidenceSource.MOCK_VERIFIED,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    async def execute(self, request: ExecutionRequest, model: ModelSpec) -> NormalizedResponse:
        """Send one documented chat completion request and normalize the result."""

        if model.provider is not ProviderName.GROQ:
            self._reject(FailureCode.INVALID_REQUEST)
        started = time.perf_counter_ns()
        body = {
            "model": model.provider_model_id,
            "messages": [
                {"role": message.role.value, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_completion_tokens": request.max_output_tokens,
        }
        # GPT-OSS supports variable reasoning effort; use the lowest to
        # minimize billable reasoning tokens. External tools stay disabled.
        # Only applied to models that document reasoning_effort support.
        if "gpt-oss" in getattr(model, "provider_model_id", ""):
            body["reasoning_effort"] = "low"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
        }
        response = await self._managed.request("POST", _CHAT_PATH, json_body=body, headers=headers)
        if response.status_code >= 400:
            self._reject_response(response)
        payload = parse_json_response(response)
        if not isinstance(payload, dict):
            self._reject(FailureCode.INVALID_RESPONSE)

        text = self._extract_text(payload.get("choices"))
        served_model = _safe_identifier(payload.get("model"))
        if served_model is not None and served_model != model.provider_model_id:
            self._reject(FailureCode.SERVED_MODEL_MISMATCH)
        request_id = extract_provider_request_id(response) or _body_request_id(payload)

        usage_data = payload.get("usage")
        usage_map = usage_data if isinstance(usage_data, dict) else {}
        cached = _cached_tokens(usage_map.get("prompt_tokens_details"))
        usage = TokenUsage(
            input_tokens=_optional_count(usage_map.get("prompt_tokens")),
            output_tokens=_optional_count(usage_map.get("completion_tokens")),
            cached_tokens=cached,
            total_tokens=_optional_count(usage_map.get("total_tokens")),
        )
        timing = ProviderTiming(
            software_duration_ms=(time.perf_counter_ns() - started) / 1_000_000,
            provider_reported_total_ms=_seconds_to_ms(usage_map.get("total_time")),
            provider_reported_prompt_ms=_seconds_to_ms(usage_map.get("prompt_time")),
            provider_reported_completion_ms=_seconds_to_ms(usage_map.get("completion_time")),
            provider_reported_load_ms=None,
            provider_reported_eval_ms=None,
            synthetic_provider_latency_ms=None,
        )
        identity = ProviderIdentity(
            provider=ProviderName.GROQ,
            requested_model_id=model.provider_model_id,
            served_model_id=served_model,
            resolved_model_revision=_safe_identifier(payload.get("system_fingerprint")),
            provider_request_id=request_id,
        )
        try:
            return NormalizedResponse(
                text=text,
                identity=identity,
                usage=usage,
                finish_reason=_finish_reason(payload.get("choices")),
                timing=timing,
                evidence_source=self._evidence_source,
                synthetic_cost=None,
            )
        except ValidationError:
            self._reject(FailureCode.INVALID_RESPONSE)
        raise AssertionError("unreachable")

    async def aclose(self) -> None:
        """Close only an owned HTTPX client."""

        await self._managed.aclose()

    @staticmethod
    def _reject(code: FailureCode) -> NoReturn:
        raise ProviderInvocationError(
            build_error(code, evidence_source=EvidenceSource.MOCK_VERIFIED)
        )

    @staticmethod
    def _reject_response(response: httpx.Response) -> NoReturn:
        """Classify status and allowlisted error codes without reading messages."""

        code = failure_code_for_status(response.status_code)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                provider_code = error.get("code")
                if isinstance(provider_code, str):
                    code = _ERROR_CODES.get(provider_code, code)
        raise ProviderInvocationError(
            build_error(
                code,
                status_code=response.status_code,
                provider_request_id=extract_provider_request_id(response),
                evidence_source=EvidenceSource.MOCK_VERIFIED,
            )
        )

    @staticmethod
    def _extract_text(choices: Any) -> str:
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            GroqProvider._reject(FailureCode.INVALID_RESPONSE)
        message = choices[0].get("message")
        if not isinstance(message, dict):
            GroqProvider._reject(FailureCode.INVALID_RESPONSE)
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            GroqProvider._reject(FailureCode.INVALID_RESPONSE)
        return content


def _safe_identifier(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    return candidate if _SAFE_IDENTIFIER.fullmatch(candidate) else None


def _body_request_id(payload: dict[str, Any]) -> str | None:
    extra = payload.get("x_groq")
    if not isinstance(extra, dict):
        return None
    return _safe_identifier(extra.get("id"))


def _cached_tokens(value: Any) -> int | None:
    if not isinstance(value, dict):
        return None
    return _optional_count(value.get("cached_tokens"))


def _optional_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _seconds_to_ms(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        seconds = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not seconds.is_finite() or seconds < 0 or seconds > Decimal(86_400):
        return None
    return float(seconds * Decimal(1_000))


def _finish_reason(choices: Any) -> FinishReason:
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return FinishReason.UNKNOWN
    reason = choices[0].get("finish_reason")
    if not isinstance(reason, str):
        return FinishReason.UNKNOWN
    return _FINISH_REASONS.get(reason.lower(), FinishReason.UNKNOWN)
