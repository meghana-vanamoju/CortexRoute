"""Unit tests for the mock-verified Gemini v1 generateContent adapter."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from cortexroute.domain import (
    ConversationMessage,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    MessageRole,
    ProviderName,
)
from cortexroute.providers import GeminiProvider, ProviderAdapter, ProviderInvocationError
from cortexroute.registry import load_model_registry
from tests.support.http_adapters import HttpAdapterHarness

MODEL_KEY = "gemini/gemini-4-carbon"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/"
PROMPT_MARKER = "SyntheticGeminiMarker-1c73"
SYNTHETIC_KEY = "synthetic-gemini-key-no-credential"


def _model() -> Any:
    return load_model_registry().get_model(MODEL_KEY)


def _request() -> ExecutionRequest:
    return ExecutionRequest(
        request_id="req-gemini-1",
        model_key=MODEL_KEY,
        messages=(
            ConversationMessage(role=MessageRole.SYSTEM, content="Synthetic system instruction."),
            ConversationMessage(role=MessageRole.USER, content="Synthetic prior question."),
            ConversationMessage(role=MessageRole.ASSISTANT, content="Synthetic prior answer."),
            ConversationMessage(role=MessageRole.USER, content=PROMPT_MARKER),
        ),
        temperature=0.4,
        max_output_tokens=96,
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Synthetic Gemini reply."}],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 9,
            "candidatesTokenCount": 6,
            "totalTokenCount": 15,
            "cachedContentTokenCount": 2,
        },
        "modelVersion": "gemini-4-carbon-001",
        "responseId": "resp-synthetic-1",
    }
    payload.update(overrides)
    return payload


def _harness(handler: Any) -> HttpAdapterHarness:
    spec = load_model_registry().get_provider(ProviderName.GEMINI)
    return HttpAdapterHarness(spec, GEMINI_BASE_URL, handler)


def _provider(harness: HttpAdapterHarness) -> GeminiProvider:
    return GeminiProvider(
        _model(), SecretStr(SYNTHETIC_KEY), harness.base_url, client=harness.client()
    )


def test_gemini_adapter_satisfies_contract() -> None:
    provider = GeminiProvider(_model(), SecretStr(SYNTHETIC_KEY))

    assert isinstance(provider, ProviderAdapter)
    assert provider.provider_name == ProviderName.GEMINI.value
    assert provider.health().configured is True
    assert provider.health().invocation_allowed is False
    assert provider.health().evidence_source is EvidenceSource.MOCK_VERIFIED
    assert provider.capabilities() == _model().capabilities
    asyncio.run(provider.aclose())


def test_documented_v1_generate_content_request_is_exact() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert (
            str(request.url)
            == "https://generativelanguage.googleapis.com/v1/models/gemini-4-carbon:generateContent"
        )
        assert request.url.query == b""
        assert request.headers.get("x-goog-api-key") == SYNTHETIC_KEY
        assert SYNTHETIC_KEY not in str(request.url)
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["system_instruction"] == {"parts": [{"text": "Synthetic system instruction."}]}
        assert body["contents"] == [
            {"role": "user", "parts": [{"text": "Synthetic prior question."}]},
            {"role": "model", "parts": [{"text": "Synthetic prior answer."}]},
            {"role": "user", "parts": [{"text": PROMPT_MARKER}]},
        ]
        assert body["generationConfig"] == {
            "temperature": 0.4,
            "maxOutputTokens": 96,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        }
        return httpx.Response(200, json=_payload())

    harness = _harness(handler)

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.text == "Synthetic Gemini reply."
        await provider.aclose()

    asyncio.run(run())
    assert len(harness.requests) == 1


def test_usage_model_version_and_request_id_are_normalized() -> None:
    harness = _harness(
        lambda _request: httpx.Response(
            200, json=_payload(), headers={"x-goog-request-id": "req-header-gemini"}
        )
    )

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.provider is ProviderName.GEMINI
        assert response.identity.requested_model_id == "gemini-4-carbon"
        assert response.identity.served_model_id == "gemini-4-carbon-001"
        assert response.identity.resolved_model_revision is None
        assert response.identity.provider_request_id == "req-header-gemini"
        assert response.usage.input_tokens == 9
        assert response.usage.output_tokens == 6
        assert response.usage.cached_tokens == 2
        assert response.usage.total_tokens == 15
        assert response.timing.software_duration_ms >= 0
        assert response.timing.provider_reported_total_ms is None
        assert response.finish_reason is FinishReason.STOP
        assert response.evidence_source is EvidenceSource.MOCK_VERIFIED
        assert response.synthetic_cost is None
        await provider.aclose()

    asyncio.run(run())


def test_body_request_id_derived_total_and_multiple_text_parts() -> None:
    payload = _payload()
    payload["usageMetadata"].pop("totalTokenCount")
    payload["usageMetadata"].pop("cachedContentTokenCount")
    payload["usageMetadata"]["promptTokensDetails"] = {"cachedContentTokenCount": 4}
    payload["candidates"][0]["content"]["parts"] = [
        {"text": "Synthetic first part."},
        {"text": "Synthetic second part."},
    ]
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.text == "Synthetic first part.\nSynthetic second part."
        assert response.identity.provider_request_id == "resp-synthetic-1"
        assert response.usage.cached_tokens == 4
        assert response.usage.total_tokens == 15
        await provider.aclose()

    asyncio.run(run())


def test_optional_metadata_stays_none() -> None:
    payload = {
        "candidates": [{"content": {"parts": [{"text": "Synthetic reply."}]}}],
    }
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.served_model_id is None
        assert response.identity.provider_request_id is None
        assert response.usage.input_tokens is None
        assert response.usage.output_tokens is None
        assert response.usage.cached_tokens is None
        assert response.usage.total_tokens is None
        assert response.finish_reason is FinishReason.UNKNOWN
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("STOP", FinishReason.STOP),
        ("MAX_TOKENS", FinishReason.LENGTH),
        ("TOOL_CALLS", FinishReason.TOOL_CALLS),
        ("OTHER", FinishReason.UNKNOWN),
    ],
)
def test_finish_reason_mapping(reason: str, expected: FinishReason) -> None:
    payload = _payload()
    payload["candidates"][0]["finishReason"] = reason
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.finish_reason is expected
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "BLOCKLIST"])
def test_safety_finish_reasons_are_rejected(reason: str) -> None:
    payload = _payload()
    payload["candidates"][0]["finishReason"] = reason
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is FailureCode.CONTENT_REJECTION
        assert PROMPT_MARKER not in str(error.value)
        assert SYNTHETIC_KEY not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


def test_prompt_feedback_block_is_rejected_without_reading_reason() -> None:
    payload = {"promptFeedback": {"blockReason": "SAFETY", "safetyRatings": ["sensitive"]}}
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is FailureCode.CONTENT_REJECTION
        assert "sensitive" not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": []},
        {"candidates": "not-a-list"},
        {"candidates": [{"content": "not-an-object"}]},
        {"candidates": [{"content": {"parts": []}}]},
        {"candidates": [{"content": {"parts": [{"text": ""}]}}]},
        {"candidates": [{"content": {"parts": [{"data": "not-text"}]}}]},
        {"candidates": [{"content": {"parts": ["not-an-object"]}}]},
    ],
)
def test_empty_non_text_and_malformed_responses_are_sanitized(payload: dict[str, Any]) -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is FailureCode.INVALID_RESPONSE
        assert PROMPT_MARKER not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


def test_non_json_success_response_is_sanitized() -> None:
    harness = _harness(
        lambda _request: httpx.Response(200, text=f"sensitive payload {PROMPT_MARKER}")
    )

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is FailureCode.INVALID_RESPONSE
        assert PROMPT_MARKER not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, FailureCode.INVALID_REQUEST),
        (401, FailureCode.INVALID_CREDENTIAL),
        (403, FailureCode.PERMISSION_DENIED),
        (404, FailureCode.UNKNOWN_MODEL),
        (408, FailureCode.TIMEOUT),
        (429, FailureCode.RATE_LIMITING),
        (500, FailureCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_http_status_failures_are_classified(status: int, expected: FailureCode) -> None:
    harness = _harness(
        lambda _request: httpx.Response(
            status,
            json={"error": {"status": "UNRECOGNIZED", "message": f"sensitive {SYNTHETIC_KEY}"}},
            headers={"x-request-id": "req-error-gemini"},
        )
    )

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is expected
        assert error.value.error.status_code == status
        assert error.value.error.provider_request_id == "req-error-gemini"
        assert "sensitive" not in str(error.value)
        assert SYNTHETIC_KEY not in str(error.value)
        assert PROMPT_MARKER not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("error_status", "expected"),
    [
        ("INVALID_ARGUMENT", FailureCode.INVALID_REQUEST),
        ("API_KEY_INVALID", FailureCode.INVALID_CREDENTIAL),
        ("PERMISSION_DENIED", FailureCode.PERMISSION_DENIED),
        ("NOT_FOUND", FailureCode.UNKNOWN_MODEL),
        ("RESOURCE_EXHAUSTED", FailureCode.RATE_LIMITING),
    ],
)
def test_allowlisted_error_statuses_are_distinguished(
    error_status: str, expected: FailureCode
) -> None:
    harness = _harness(
        lambda _request: httpx.Response(
            429,
            json={"error": {"status": error_status, "message": "sensitive provider text"}},
        )
    )

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is expected
        assert error.value.error.status_code == 429
        assert "sensitive" not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


def test_missing_credential_is_rejected_before_transport() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))

    with pytest.raises(ProviderInvocationError) as error:
        GeminiProvider(_model(), None, harness.base_url, client=harness.client())
    assert error.value.error.code is FailureCode.MISSING_CREDENTIAL
    assert harness.requests == []


def test_wrong_model_provider_is_rejected_before_transport() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))
    wrong_model = load_model_registry().get_model("simulation/mock-echo-v1")
    provider = _provider(harness)

    async def run() -> None:
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), wrong_model)
        assert error.value.error.code is FailureCode.INVALID_REQUEST
        await provider.aclose()

    asyncio.run(run())
    assert harness.requests == []


def test_caller_owned_client_remains_open() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))
    client = harness.client()

    async def run() -> None:
        provider = GeminiProvider(
            _model(), SecretStr(SYNTHETIC_KEY), harness.base_url, client=client
        )
        await provider.aclose()
        assert client.is_closed is False
        await client.aclose()

    asyncio.run(run())
