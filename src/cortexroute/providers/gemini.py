"""Gemini v1 ``generateContent`` adapter.

The documented endpoint is
``POST https://generativelanguage.googleapis.com/v1/models/{model}:generateContent``
with an ``x-goog-api-key`` header. Stage 3A tests inject an HTTPX
``MockTransport`` client; no newer API version, live inference, key lookup,
entitlement check, or quota verification is performed here.
"""

from __future__ import annotations

import re
import time
from typing import Any, NoReturn

import httpx
from pydantic import SecretStr, ValidationError

from cortexroute.domain import (
    ConversationMessage,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    MessageRole,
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

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/"
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:/-]{1,160}$")
_SAFE_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ROLES = {MessageRole.USER: "user", MessageRole.ASSISTANT: "model"}
_FINISH_REASONS = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "TOOL_CALLS": FinishReason.TOOL_CALLS,
}
_SAFETY_FINISH_REASONS = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"})
_ERROR_STATUSES = {
    "INVALID_ARGUMENT": FailureCode.INVALID_REQUEST,
    "API_KEY_INVALID": FailureCode.INVALID_CREDENTIAL,
    "PERMISSION_DENIED": FailureCode.PERMISSION_DENIED,
    "NOT_FOUND": FailureCode.UNKNOWN_MODEL,
    "RESOURCE_EXHAUSTED": FailureCode.RATE_LIMITING,
    "DEADLINE_EXCEEDED": FailureCode.TIMEOUT,
    "UNAVAILABLE": FailureCode.PROVIDER_UNAVAILABLE,
    "INTERNAL": FailureCode.PROVIDER_UNAVAILABLE,
}


class GeminiProvider:
    """Provider-neutral adapter over Gemini's documented v1 endpoint."""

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
        if model.provider is not ProviderName.GEMINI:
            self._reject(FailureCode.INVALID_REQUEST)
        if api_key is None or not api_key.get_secret_value().strip():
            self._reject(FailureCode.MISSING_CREDENTIAL)
        self._api_key = api_key
        self._model = model
        self._evidence_source = evidence_source
        self._spec = provider_spec or load_model_registry().get_provider(ProviderName.GEMINI)
        self._managed = create_managed_client(
            self._spec,
            base_url or DEFAULT_GEMINI_BASE_URL,
            timeout_seconds,
            client=client,
        )

    @property
    def provider_name(self) -> str:
        return ProviderName.GEMINI.value

    def health(self) -> AdapterHealth:
        return AdapterHealth(
            configured=True,
            invocation_allowed=False,
            evidence_source=self._evidence_source,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    async def execute(self, request: ExecutionRequest, model: ModelSpec) -> NormalizedResponse:
        """Send one documented generateContent request and normalize the result."""

        if model.provider is not ProviderName.GEMINI:
            self._reject(FailureCode.INVALID_REQUEST)
        model_id = model.provider_model_id
        if _SAFE_MODEL_ID.fullmatch(model_id) is None:
            self._reject(FailureCode.INVALID_REQUEST)
        started = time.perf_counter_ns()
        contents, system_instruction = _map_messages(request.messages)
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens,
            },
        }
        # Apply thinking configuration only to models that document support.
        model_id = model.provider_model_id
        if "gemini-3" in model_id or "gemini-2.5" in model_id:
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "minimal"}
        if system_instruction is not None:
            body["system_instruction"] = system_instruction
        headers = {
            "Accept": "application/json",
            "x-goog-api-key": self._api_key.get_secret_value(),
        }
        path = f"v1beta/models/{model_id}:generateContent"
        response = await self._managed.request("POST", path, json_body=body, headers=headers)
        if response.status_code >= 400:
            self._reject_response(response)
        payload = parse_json_response(response)
        if not isinstance(payload, dict):
            self._reject(FailureCode.INVALID_RESPONSE)

        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and isinstance(feedback.get("blockReason"), str):
            self._reject(FailureCode.CONTENT_REJECTION)
        candidates = payload.get("candidates")
        if (
            not isinstance(candidates, list)
            or not candidates
            or not isinstance(candidates[0], dict)
        ):
            self._reject(FailureCode.INVALID_RESPONSE)
        candidate = candidates[0]
        if candidate.get("finishReason") in _SAFETY_FINISH_REASONS:
            self._reject(FailureCode.CONTENT_REJECTION)
        text = _extract_text(candidate.get("content"))

        usage_data = payload.get("usageMetadata")
        usage_map = usage_data if isinstance(usage_data, dict) else {}
        prompt_tokens = _optional_count(usage_map.get("promptTokenCount"))
        visible_output_tokens = _optional_count(usage_map.get("candidatesTokenCount"))
        thinking_tokens = _optional_count(usage_map.get("thoughtsTokenCount"))
        # Billable output includes thinking tokens; fold them into output_tokens
        # so cost accounting covers all billable output without double counting.
        if visible_output_tokens is not None or thinking_tokens is not None:
            output_tokens = (visible_output_tokens or 0) + (thinking_tokens or 0)
        else:
            output_tokens = None
        total_tokens = _optional_count(usage_map.get("totalTokenCount"))
        if total_tokens is None and prompt_tokens is not None and output_tokens is not None:
            total_tokens = prompt_tokens + output_tokens
        usage = TokenUsage(
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_tokens=_cached_tokens(usage_map),
            total_tokens=total_tokens,
            thinking_tokens=thinking_tokens,
        )
        identity = ProviderIdentity(
            provider=ProviderName.GEMINI,
            requested_model_id=model_id,
            served_model_id=_safe_identifier(payload.get("modelVersion")),
            resolved_model_revision=None,
            provider_request_id=extract_provider_request_id(response)
            or _safe_identifier(payload.get("responseId")),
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
                finish_reason=_finish_reason(candidate.get("finishReason")),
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
        """Classify status and allowlisted error statuses without reading messages."""

        code = failure_code_for_status(response.status_code)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                status = error.get("status")
                if isinstance(status, str):
                    code = _ERROR_STATUSES.get(status, code)
        raise ProviderInvocationError(
            build_error(
                code,
                status_code=response.status_code,
                provider_request_id=extract_provider_request_id(response),
                evidence_source=EvidenceSource.MOCK_VERIFIED,
            )
        )


def _map_messages(
    messages: tuple[ConversationMessage, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    contents: list[dict[str, Any]] = []
    system_instruction: dict[str, Any] | None = None
    for message in messages:
        part = {"text": message.content}
        if message.role is MessageRole.SYSTEM:
            system_instruction = {"parts": [part]}
            continue
        contents.append({"role": _ROLES[message.role], "parts": [part]})
    return contents, system_instruction


def _extract_text(content: Any) -> str:
    if not isinstance(content, dict):
        GeminiProvider._reject(FailureCode.INVALID_RESPONSE)
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        GeminiProvider._reject(FailureCode.INVALID_RESPONSE)
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            GeminiProvider._reject(FailureCode.INVALID_RESPONSE)
        text = part.get("text")
        if not isinstance(text, str):
            GeminiProvider._reject(FailureCode.INVALID_RESPONSE)
        texts.append(text)
    result = "\n".join(texts).strip()
    if not result:
        GeminiProvider._reject(FailureCode.INVALID_RESPONSE)
    return result


def _safe_identifier(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    return candidate if _SAFE_IDENTIFIER.fullmatch(candidate) else None


def _optional_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _cached_tokens(usage: dict[str, Any]) -> int | None:
    direct = _optional_count(usage.get("cachedContentTokenCount"))
    if direct is not None:
        return direct
    details = usage.get("promptTokensDetails")
    if isinstance(details, dict):
        return _optional_count(details.get("cachedContentTokenCount"))
    return None


def _finish_reason(value: Any) -> FinishReason:
    if not isinstance(value, str):
        return FinishReason.UNKNOWN
    return _FINISH_REASONS.get(value.upper(), FinishReason.UNKNOWN)
