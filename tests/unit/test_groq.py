"""Unit tests for the mock-verified Groq chat completion adapter."""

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
from cortexroute.providers import GroqProvider, ProviderAdapter, ProviderInvocationError
from cortexroute.registry import load_model_registry
from tests.support.http_adapters import HttpAdapterHarness

MODEL_KEY = "groq/openai/gpt-oss-20b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1/"
PROMPT_MARKER = "SyntheticGroqMarker-8b42"
SYNTHETIC_KEY = "synthetic-groq-key-no-credential"


def _model() -> Any:
    return load_model_registry().get_model(MODEL_KEY)


def _request() -> ExecutionRequest:
    return ExecutionRequest(
        request_id="req-groq-1",
        model_key=MODEL_KEY,
        messages=(
            ConversationMessage(role=MessageRole.SYSTEM, content="Synthetic system instruction."),
            ConversationMessage(role=MessageRole.USER, content=PROMPT_MARKER),
        ),
        temperature=0.2,
        max_output_tokens=64,
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "chatcmpl-synthetic",
        "model": "openai/gpt-oss-20b",
        "system_fingerprint": "fp_synthetic_1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Synthetic Groq reply."},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
            "queue_time": 0.01,
            "prompt_time": 0.02,
            "completion_time": 0.03,
            "total_time": 0.06,
        },
        "x_groq": {"id": "req-body-synthetic"},
    }
    payload.update(overrides)
    return payload


def _harness(handler: Any) -> HttpAdapterHarness:
    spec = load_model_registry().get_provider(ProviderName.GROQ)
    return HttpAdapterHarness(spec, GROQ_BASE_URL, handler)


def _provider(harness: HttpAdapterHarness) -> GroqProvider:
    return GroqProvider(
        _model(), SecretStr(SYNTHETIC_KEY), harness.base_url, client=harness.client()
    )


def test_groq_adapter_satisfies_contract() -> None:
    provider = GroqProvider(_model(), SecretStr(SYNTHETIC_KEY))

    assert isinstance(provider, ProviderAdapter)
    assert provider.provider_name == ProviderName.GROQ.value
    assert provider.health().configured is True
    assert provider.health().invocation_allowed is False
    assert provider.health().evidence_source is EvidenceSource.MOCK_VERIFIED
    assert provider.capabilities() == _model().capabilities
    asyncio.run(provider.aclose())


def test_documented_chat_completion_request_is_exact() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.url.query == b""
        assert request.headers.get("authorization") == f"Bearer {SYNTHETIC_KEY}"
        assert request.headers.get("accept") == "application/json"
        assert SYNTHETIC_KEY not in str(request.url)
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-oss-20b"
        assert body["temperature"] == pytest.approx(0.2)
        assert body["max_completion_tokens"] == 64
        assert body["messages"] == [
            {"role": "system", "content": "Synthetic system instruction."},
            {"role": "user", "content": PROMPT_MARKER},
        ]
        return httpx.Response(200, json=_payload())

    harness = _harness(handler)

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.text == "Synthetic Groq reply."
        await provider.aclose()

    asyncio.run(run())
    assert len(harness.requests) == 1


def test_usage_timing_request_id_and_finish_reason_are_normalized() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_payload(), headers={"x-groq-request-id": "req-header-synthetic"}
        )

    harness = _harness(handler)

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.provider is ProviderName.GROQ
        assert response.identity.requested_model_id == "openai/gpt-oss-20b"
        assert response.identity.served_model_id == "openai/gpt-oss-20b"
        assert response.identity.resolved_model_revision == "fp_synthetic_1"
        assert response.identity.provider_request_id == "req-header-synthetic"
        assert response.usage.input_tokens == 7
        assert response.usage.output_tokens == 5
        assert response.usage.cached_tokens is None
        assert response.usage.total_tokens == 12
        assert response.timing.provider_reported_total_ms == pytest.approx(60.0)
        assert response.timing.provider_reported_prompt_ms == pytest.approx(20.0)
        assert response.timing.provider_reported_completion_ms == pytest.approx(30.0)
        assert response.timing.provider_reported_load_ms is None
        assert response.timing.provider_reported_eval_ms is None
        assert response.timing.synthetic_provider_latency_ms is None
        assert response.timing.software_duration_ms >= 0
        assert response.finish_reason is FinishReason.STOP
        assert response.evidence_source is EvidenceSource.MOCK_VERIFIED
        assert response.synthetic_cost is None
        await provider.aclose()

    asyncio.run(run())


def test_body_request_id_and_cached_tokens_are_normalized() -> None:
    payload = _payload()
    payload["usage"]["prompt_tokens_details"] = {"cached_tokens": 3}
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.provider_request_id == "req-body-synthetic"
        assert response.usage.cached_tokens == 3
        await provider.aclose()

    asyncio.run(run())


def test_optional_metadata_stays_none() -> None:
    payload = {
        "choices": [{"message": {"content": "Synthetic reply."}}],
    }
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.served_model_id is None
        assert response.identity.resolved_model_revision is None
        assert response.identity.provider_request_id is None
        assert response.usage.input_tokens is None
        assert response.usage.output_tokens is None
        assert response.usage.cached_tokens is None
        assert response.usage.total_tokens is None
        assert response.timing.provider_reported_total_ms is None
        assert response.timing.provider_reported_prompt_ms is None
        assert response.timing.provider_reported_completion_ms is None
        assert response.timing.provider_reported_load_ms is None
        assert response.timing.provider_reported_eval_ms is None
        assert response.finish_reason is FinishReason.UNKNOWN
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stop", FinishReason.STOP),
        ("length", FinishReason.LENGTH),
        ("tool_calls", FinishReason.TOOL_CALLS),
        ("content_filter", FinishReason.CONTENT_FILTER),
        ("unrecognized", FinishReason.UNKNOWN),
    ],
)
def test_finish_reason_mapping(reason: str, expected: FinishReason) -> None:
    payload = _payload()
    payload["choices"][0]["finish_reason"] = reason
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.finish_reason is expected
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": "not-a-list"},
        {"choices": [{"message": "not-an-object"}]},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"content": ["not", "text"]}}]},
        {"model": "other-model", "choices": [{"message": {"content": "Synthetic reply."}}]},
    ],
)
def test_malformed_or_mismatched_responses_are_sanitized(payload: dict[str, Any]) -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code in {
            FailureCode.INVALID_RESPONSE,
            FailureCode.SERVED_MODEL_MISMATCH,
        }
        assert error.value.error.evidence_source is EvidenceSource.MOCK_VERIFIED
        assert PROMPT_MARKER not in str(error.value)
        assert SYNTHETIC_KEY not in str(error.value)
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
            json={"error": {"code": "unrecognized", "message": f"sensitive {SYNTHETIC_KEY}"}},
            headers={"x-request-id": "req-error-synthetic"},
        )
    )

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is expected
        assert error.value.error.status_code == status
        assert error.value.error.provider_request_id == "req-error-synthetic"
        assert "sensitive" not in str(error.value)
        assert SYNTHETIC_KEY not in str(error.value)
        assert PROMPT_MARKER not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("error_code", "expected"),
    [
        ("invalid_api_key", FailureCode.INVALID_CREDENTIAL),
        ("permission_denied", FailureCode.PERMISSION_DENIED),
        ("rate_limit_exceeded", FailureCode.RATE_LIMITING),
        ("insufficient_quota", FailureCode.QUOTA_EXHAUSTION),
        ("service_unavailable", FailureCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_allowlisted_provider_error_codes_are_distinguished(
    error_code: str, expected: FailureCode
) -> None:
    harness = _harness(
        lambda _request: httpx.Response(
            429, json={"error": {"code": error_code, "message": "sensitive provider text"}}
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
        GroqProvider(_model(), None, harness.base_url, client=harness.client())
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
        provider = GroqProvider(_model(), SecretStr(SYNTHETIC_KEY), harness.base_url, client=client)
        await provider.aclose()
        assert client.is_closed is False
        await client.aclose()

    asyncio.run(run())
