"""OpenRouter chat completion adapter with routing fallbacks disabled.

The documented endpoint is
``POST https://openrouter.ai/api/v1/chat/completions`` with bearer auth and the
``X-OpenRouter-Metadata: enabled`` opt-in. Only one explicit registry-listed
model is accepted; automatic routers, fallback model arrays, and price,
latency, or throughput sorting parameters are never sent. No live inference,
price lookup, entitlement check, or quota determination occurs in Stage 3A.
"""

from __future__ import annotations

import re
import time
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
    ProviderRoutingMetadata,
    ProviderSpec,
    ProviderTiming,
    TokenUsage,
    UnknownModelError,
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

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/"
_CHAT_PATH = "chat/completions"
# Official endpoint metadata: provider.only expects the slug (``tag``), while
# router metadata reports the human-readable ``provider_name``.
GOOGLE_AI_STUDIO_PROVIDER_SLUG = "google-ai-studio"
GOOGLE_AI_STUDIO_PROVIDER_NAME = "Google AI Studio"
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,191}$")
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_PROVIDER_LABEL = re.compile(r"^[A-Z][A-Za-z0-9]*(?: [A-Z][A-Za-z0-9]*){0,7}$")
_AUTO_ROUTER = re.compile(r"^(?:openrouter/)?auto(?:[:/-].*)?$", re.IGNORECASE)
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


class OpenRouterProvider:
    """Provider-neutral adapter over OpenRouter's documented chat endpoint."""

    def __init__(
        self,
        model: ModelSpec,
        api_key: SecretStr | None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        *,
        client: httpx.AsyncClient | None = None,
        provider_spec: ProviderSpec | None = None,
        pinned_provider: str | None = None,
        expected_provider_name: str | None = None,
        evidence_source: EvidenceSource = EvidenceSource.MOCK_VERIFIED,
    ) -> None:
        if model.provider is not ProviderName.OPENROUTER:
            self._reject(FailureCode.INVALID_REQUEST)
        if api_key is None or not api_key.get_secret_value().strip():
            self._reject(FailureCode.MISSING_CREDENTIAL)
        model_id = model.provider_model_id
        if (
            _AUTO_ROUTER.fullmatch(model_id)
            or "," in model_id
            or any(char.isspace() for char in model_id)
        ):
            self._reject(FailureCode.INVALID_REQUEST)
        self._require_registered_model(model_id)
        self._api_key = api_key
        self._model = model
        self._pinned_provider = pinned_provider
        self._expected_provider_name = expected_provider_name
        self._evidence_source = evidence_source
        self._spec = provider_spec or load_model_registry().get_provider(ProviderName.OPENROUTER)
        self._managed = create_managed_client(
            self._spec,
            base_url or DEFAULT_OPENROUTER_BASE_URL,
            timeout_seconds,
            client=client,
        )

    @property
    def provider_name(self) -> str:
        return ProviderName.OPENROUTER.value

    def health(self) -> AdapterHealth:
        return AdapterHealth(
            configured=True,
            invocation_allowed=False,
            evidence_source=EvidenceSource.MOCK_VERIFIED,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    async def execute(self, request: ExecutionRequest, model: ModelSpec) -> NormalizedResponse:
        """Send one explicit, fallback-free chat completion request."""

        if model.provider is not ProviderName.OPENROUTER:
            self._reject(FailureCode.INVALID_REQUEST)
        model_id = model.provider_model_id
        if _AUTO_ROUTER.fullmatch(model_id) or "," in model_id:
            self._reject(FailureCode.INVALID_REQUEST)
        self._require_registered_model(model_id)
        started = time.perf_counter_ns()
        provider_routing: dict[str, Any] = {
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        if self._pinned_provider is not None:
            provider_routing["only"] = [self._pinned_provider]
        body = {
            "model": model_id,
            "messages": [
                {"role": message.role.value, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "provider": provider_routing,
        }
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "X-OpenRouter-Metadata": "enabled",
        }
        response = await self._managed.request("POST", _CHAT_PATH, json_body=body, headers=headers)
        if response.status_code >= 400:
            self._reject_response(response)
        payload = parse_json_response(response)
        if not isinstance(payload, dict):
            self._reject(FailureCode.INVALID_RESPONSE)

        text = self._extract_text(payload.get("choices"))
        served_model = _safe_identifier(payload.get("model"))
        routing = _routing_metadata(payload.get("openrouter_metadata"))
        if served_model is not None and served_model != model_id:
            if routing is None or routing.selected_endpoint_model != served_model:
                self._reject(FailureCode.SERVED_MODEL_MISMATCH)
        if self._pinned_provider is not None:
            # A pinned request is only successful when router metadata proves
            # the exact authorized model and upstream handled it on attempt 1.
            if routing is None or routing.attempt != 1:
                self._reject(FailureCode.SERVED_MODEL_MISMATCH)
            if served_model != model_id or routing.selected_endpoint_model != served_model:
                self._reject(FailureCode.SERVED_MODEL_MISMATCH)
            accepted_provider_identifiers = {self._pinned_provider}
            if self._expected_provider_name is not None:
                accepted_provider_identifiers.add(self._expected_provider_name)
            if routing.selected_provider not in accepted_provider_identifiers:
                self._reject(FailureCode.SERVED_MODEL_MISMATCH)

        usage_data = payload.get("usage")
        usage_map = usage_data if isinstance(usage_data, dict) else {}
        prompt_tokens = _optional_count(usage_map.get("prompt_tokens"))
        output_tokens = _optional_count(usage_map.get("completion_tokens"))
        total_tokens = _optional_count(usage_map.get("total_tokens"))
        if total_tokens is None and prompt_tokens is not None and output_tokens is not None:
            total_tokens = prompt_tokens + output_tokens
        cached = _cached_tokens(usage_map.get("prompt_tokens_details"))
        usage = TokenUsage(
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached,
            total_tokens=total_tokens,
        )
        identity = ProviderIdentity(
            provider=ProviderName.OPENROUTER,
            requested_model_id=model_id,
            served_model_id=served_model,
            resolved_model_revision=_safe_identifier(payload.get("system_fingerprint")),
            provider_request_id=extract_provider_request_id(response)
            or _safe_identifier(payload.get("id")),
        )
        timing = ProviderTiming(
            software_duration_ms=(time.perf_counter_ns() - started) / 1_000_000,
            provider_reported_total_ms=None,
            provider_reported_load_ms=None,
            provider_reported_eval_ms=None,
            synthetic_provider_latency_ms=None,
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
                routing_metadata=routing,
            )
        except ValidationError:
            self._reject(FailureCode.INVALID_RESPONSE)
        raise AssertionError("unreachable")

    async def aclose(self) -> None:
        """Close only an owned HTTPX client."""

        await self._managed.aclose()

    @staticmethod
    def _require_registered_model(model_id: str) -> None:
        registry = load_model_registry()
        try:
            registered = registry.get_model(f"openrouter/{model_id}")
        except UnknownModelError:
            OpenRouterProvider._reject(FailureCode.UNKNOWN_MODEL)
        if registered.provider_model_id != model_id:
            OpenRouterProvider._reject(FailureCode.INVALID_REQUEST)

    @staticmethod
    def _reject(code: FailureCode) -> NoReturn:
        raise ProviderInvocationError(
            build_error(code, evidence_source=EvidenceSource.MOCK_VERIFIED)
        )

    @staticmethod
    def _reject_response(response: httpx.Response) -> NoReturn:
        """Classify status and allowlisted error codes without reading messages."""

        code = failure_code_for_status(response.status_code)
        if response.status_code == 402:
            code = FailureCode.PERMISSION_DENIED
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
            OpenRouterProvider._reject(FailureCode.INVALID_RESPONSE)
        message = choices[0].get("message")
        if not isinstance(message, dict):
            OpenRouterProvider._reject(FailureCode.INVALID_RESPONSE)
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            OpenRouterProvider._reject(FailureCode.INVALID_RESPONSE)
        return content


def _routing_metadata(value: Any) -> ProviderRoutingMetadata | None:
    if not isinstance(value, dict):
        return None
    endpoints = value.get("endpoints")
    available: list[dict[str, Any]] = []
    count: int | None = None
    if isinstance(endpoints, dict):
        raw_available = endpoints.get("available")
        if isinstance(raw_available, list):
            available = [item for item in raw_available if isinstance(item, dict)]
        count = _optional_count(endpoints.get("total"))
        if count is None:
            count = len(available)
    selected_provider: str | None = None
    selected_endpoint_model: str | None = None
    for endpoint in available:
        if endpoint.get("selected") is not True:
            continue
        selected_provider = _provider_label(endpoint.get("provider"))
        selected_endpoint_model = _safe_identifier(endpoint.get("model"))
        break
    attempt = _optional_count(value.get("attempt"))
    if attempt is None or not 1 <= attempt <= 100:
        attempt = None
    if count is not None and count > 10_000:
        count = None
    try:
        return ProviderRoutingMetadata(
            attempt=attempt,
            region=_label(value.get("region")),
            selected_provider=selected_provider,
            selected_endpoint_model=selected_endpoint_model,
            available_endpoint_count=count,
        )
    except ValidationError:
        return None


def _safe_identifier(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    return candidate if _SAFE_IDENTIFIER.fullmatch(candidate) else None


def _label(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    return candidate if _SAFE_LABEL.fullmatch(candidate) else None


def _provider_label(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    if len(candidate) > 64:
        return None
    return candidate if _SAFE_PROVIDER_LABEL.fullmatch(candidate) else None


def _cached_tokens(value: Any) -> int | None:
    if not isinstance(value, dict):
        return None
    return _optional_count(value.get("cached_tokens"))


def _optional_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _finish_reason(choices: Any) -> FinishReason:
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return FinishReason.UNKNOWN
    reason = choices[0].get("finish_reason")
    if not isinstance(reason, str):
        return FinishReason.UNKNOWN
    return _FINISH_REASONS.get(reason.lower(), FinishReason.UNKNOWN)
