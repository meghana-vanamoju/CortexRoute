"""Ollama non-streaming chat adapter.

The documented endpoint is ``POST /api/chat`` with ``stream: false``. This
adapter performs no model pull, download, inference, GPU assumption, or live
verification in Stage 3A; tests inject an HTTPX ``MockTransport`` client.
"""

from __future__ import annotations

import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx
from pydantic import ValidationError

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
    error_from_response,
    parse_json_response,
)
from cortexroute.registry import load_model_registry
from cortexroute.verification.records import OllamaModelInspection

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/"
_CHAT_PATH = "api/chat"
_DONE_REASONS = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
}


class OllamaProvider:
    """Provider-neutral adapter over Ollama's documented chat endpoint."""

    def __init__(
        self,
        model: ModelSpec,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        *,
        client: httpx.AsyncClient | None = None,
        provider_spec: ProviderSpec | None = None,
        evidence_source: EvidenceSource = EvidenceSource.MOCK_VERIFIED,
    ) -> None:
        if model.provider is not ProviderName.OLLAMA:
            raise ProviderInvocationError(
                build_error(FailureCode.INVALID_REQUEST, evidence_source=evidence_source)
            )
        self._model = model
        self._evidence_source = evidence_source
        self._spec = provider_spec or load_model_registry().get_provider(ProviderName.OLLAMA)
        self._managed = create_managed_client(
            self._spec,
            base_url or DEFAULT_OLLAMA_BASE_URL,
            timeout_seconds,
            client=client,
        )

    @property
    def provider_name(self) -> str:
        return ProviderName.OLLAMA.value

    def health(self) -> AdapterHealth:
        return AdapterHealth(
            configured=True,
            invocation_allowed=False,
            evidence_source=EvidenceSource.LOCALLY_OBSERVED,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    async def execute(self, request: ExecutionRequest, model: ModelSpec) -> NormalizedResponse:
        """Send one non-streaming chat request and normalize its response."""

        if model.provider is not ProviderName.OLLAMA:
            raise ProviderInvocationError(build_error(FailureCode.INVALID_REQUEST))
        started = time.perf_counter_ns()
        body = {
            "model": model.provider_model_id,
            "messages": [
                {"role": message.role.value, "content": message.content}
                for message in request.messages
            ],
            "stream": False,
            "keep_alive": 0,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
                "num_ctx": request.context_limit if request.context_limit is not None else 2048,
            },
        }
        response = await self._managed.request("POST", _CHAT_PATH, json_body=body)
        if response.status_code >= 400:
            raise error_from_response(response, evidence_source=EvidenceSource.MOCK_VERIFIED)
        payload = parse_json_response(response)
        if not isinstance(payload, dict):
            self._invalid_response()

        text = self._extract_text(payload.get("message"))
        served_model = self._optional_string(payload.get("model"))
        if served_model is not None and served_model != model.provider_model_id:
            raise ProviderInvocationError(
                build_error(
                    FailureCode.SERVED_MODEL_MISMATCH, evidence_source=EvidenceSource.MOCK_VERIFIED
                )
            )

        software_duration_ms = (time.perf_counter_ns() - started) / 1_000_000
        timing = ProviderTiming(
            software_duration_ms=software_duration_ms,
            provider_reported_total_ms=_duration_ms(payload.get("total_duration")),
            provider_reported_load_ms=_duration_ms(payload.get("load_duration")),
            provider_reported_eval_ms=_duration_ms(payload.get("eval_duration")),
            synthetic_provider_latency_ms=None,
        )
        usage = TokenUsage(
            input_tokens=_optional_count(payload.get("prompt_eval_count")),
            output_tokens=_optional_count(payload.get("eval_count")),
            cached_tokens=None,
            total_tokens=_total_tokens(payload.get("prompt_eval_count"), payload.get("eval_count")),
        )
        identity = ProviderIdentity(
            provider=ProviderName.OLLAMA,
            requested_model_id=model.provider_model_id,
            served_model_id=served_model,
            resolved_model_revision=None,
            provider_request_id=None,
        )
        try:
            return NormalizedResponse(
                text=text,
                identity=identity,
                usage=usage,
                finish_reason=_done_reasons(payload.get("done"), payload.get("done_reason")),
                timing=timing,
                evidence_source=self._evidence_source,
                synthetic_cost=None,
            )
        except ValidationError:
            self._invalid_response()
        raise AssertionError("unreachable")

    async def inspect_model(self) -> OllamaModelInspection:
        """Read installed-model metadata without performing inference."""

        show_response = await self._managed.request(
            "POST",
            "api/show",
            json_body={"model": self._model.provider_model_id},
        )
        if show_response.status_code >= 400:
            raise error_from_response(show_response, evidence_source=EvidenceSource.MOCK_VERIFIED)
        show_payload = parse_json_response(show_response)
        if not isinstance(show_payload, dict):
            self._invalid_response()

        ps_response = await self._managed.request("GET", "api/ps")
        loaded_models: list[str] = []
        if ps_response.status_code < 400:
            ps_payload = parse_json_response(ps_response)
            if isinstance(ps_payload, dict) and isinstance(ps_payload.get("models"), list):
                for item in ps_payload["models"]:
                    if isinstance(item, dict):
                        name = item.get("name")
                        if isinstance(name, str) and name.strip():
                            loaded_models.append(name.strip())

        tags_response = await self._managed.request("GET", "api/tags")
        digest: str | None = None
        if tags_response.status_code < 400:
            tags_payload = parse_json_response(tags_response)
            if isinstance(tags_payload, dict) and isinstance(tags_payload.get("models"), list):
                matching = [
                    item
                    for item in tags_payload["models"]
                    if isinstance(item, dict) and item.get("name") == self._model.provider_model_id
                ]
                if len(matching) == 1:
                    candidate = matching[0].get("digest")
                    if isinstance(candidate, str) and candidate.strip():
                        candidate = candidate.strip()
                        if not re.fullmatch(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,191}$", candidate):
                            raise ProviderInvocationError(
                                build_error(
                                    FailureCode.INVALID_RESPONSE,
                                    evidence_source=self._evidence_source,
                                )
                            )
                        digest = candidate
                elif len(matching) > 1:
                    raise ProviderInvocationError(
                        build_error(
                            FailureCode.INVALID_RESPONSE,
                            evidence_source=self._evidence_source,
                        )
                    )

        context_length: int | None = None
        model_info = show_payload.get("model_info")
        if isinstance(model_info, dict):
            for key, value in model_info.items():
                if (
                    key.endswith("context_length")
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                ):
                    context_length = value
                    break
        if context_length is None:
            details = show_payload.get("details")
            if isinstance(details, dict):
                value = details.get("context_length")
                if isinstance(value, int) and not isinstance(value, bool):
                    context_length = value

        model_name = show_payload.get("model")
        if not isinstance(model_name, str) or not model_name.strip():
            model_name = self._model.provider_model_id

        return OllamaModelInspection(
            model_name=model_name.strip(),
            digest=digest,
            context_length=context_length,
            loaded_models=tuple(loaded_models),
        )

    async def aclose(self) -> None:
        """Close only an owned HTTPX client."""

        await self._managed.aclose()

    @staticmethod
    def _extract_text(message: Any) -> str:
        if not isinstance(message, dict):
            raise ProviderInvocationError(
                build_error(
                    FailureCode.INVALID_RESPONSE, evidence_source=EvidenceSource.MOCK_VERIFIED
                )
            )
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderInvocationError(
                build_error(
                    FailureCode.INVALID_RESPONSE, evidence_source=EvidenceSource.MOCK_VERIFIED
                )
            )
        return content

    @staticmethod
    def _optional_string(value: Any) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        return value

    @staticmethod
    def _invalid_response() -> None:
        raise ProviderInvocationError(
            build_error(FailureCode.INVALID_RESPONSE, evidence_source=EvidenceSource.MOCK_VERIFIED)
        )


def _duration_ms(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        return None
    try:
        nanoseconds = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not nanoseconds.is_finite() or nanoseconds < 0:
        return None
    return float(nanoseconds / Decimal(1_000_000))


def _optional_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _total_tokens(input_tokens: Any, output_tokens: Any) -> int | None:
    input_count = _optional_count(input_tokens)
    output_count = _optional_count(output_tokens)
    if input_count is None and output_count is None:
        return None
    return (input_count or 0) + (output_count or 0)


def _done_reasons(done: Any, reason: Any) -> FinishReason:
    if done is not True:
        return FinishReason.UNKNOWN
    if isinstance(reason, str):
        return _DONE_REASONS.get(reason.lower(), FinishReason.UNKNOWN)
    return FinishReason.UNKNOWN
