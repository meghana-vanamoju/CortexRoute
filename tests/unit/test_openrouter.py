"""Unit tests for the mock-verified OpenRouter chat completion adapter."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from cortexroute.domain import (
    ConversationMessage,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    MessageRole,
    ProviderName,
)
from cortexroute.providers import OpenRouterProvider, ProviderAdapter, ProviderInvocationError
from cortexroute.registry import load_model_registry
from tests.support.http_adapters import HttpAdapterHarness

MODEL_KEY = "openrouter/meta-llama/llama-3.1-8b-instruct"
MODEL_ID = "meta-llama/llama-3.1-8b-instruct"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/"
PROMPT_MARKER = "SyntheticOpenRouterMarker-6ad2"
SYNTHETIC_KEY = "synthetic-openrouter-key-no-credential"


def _model() -> Any:
    return load_model_registry().get_model(MODEL_KEY)


def _request() -> ExecutionRequest:
    return ExecutionRequest(
        request_id="req-openrouter-1",
        model_key=MODEL_KEY,
        messages=(
            ConversationMessage(role=MessageRole.SYSTEM, content="Synthetic system instruction."),
            ConversationMessage(role=MessageRole.USER, content=PROMPT_MARKER),
        ),
        temperature=0.3,
        max_output_tokens=80,
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "gen-synthetic-1",
        "model": MODEL_ID,
        "system_fingerprint": "fp_synthetic_or_1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Synthetic OpenRouter reply."},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 8,
            "completion_tokens": 6,
            "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": 2},
        },
        "openrouter_metadata": {
            "requested": MODEL_ID,
            "strategy": "direct",
            "region": "iad",
            "summary": "available=1, selected=Groq",
            "attempt": 1,
            "is_byok": False,
            "generation_time": 1234,
            "endpoints": {
                "total": 1,
                "available": [
                    {"model": MODEL_ID, "provider": "Groq", "selected": True},
                ],
            },
        },
    }
    payload.update(overrides)
    return payload


def _harness(handler: Any) -> HttpAdapterHarness:
    spec = load_model_registry().get_provider(ProviderName.OPENROUTER)
    return HttpAdapterHarness(spec, OPENROUTER_BASE_URL, handler)


def _provider(harness: HttpAdapterHarness) -> OpenRouterProvider:
    return OpenRouterProvider(
        _model(), SecretStr(SYNTHETIC_KEY), harness.base_url, client=harness.client()
    )


def test_openrouter_adapter_satisfies_contract() -> None:
    provider = OpenRouterProvider(_model(), SecretStr(SYNTHETIC_KEY))

    assert isinstance(provider, ProviderAdapter)
    assert provider.provider_name == ProviderName.OPENROUTER.value
    assert provider.health().configured is True
    assert provider.health().invocation_allowed is False
    assert provider.health().evidence_source is EvidenceSource.MOCK_VERIFIED
    assert provider.capabilities() == _model().capabilities
    asyncio.run(provider.aclose())


def test_documented_request_uses_one_explicit_model_without_sorting() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.url.query == b""
        assert request.headers.get("authorization") == f"Bearer {SYNTHETIC_KEY}"
        assert request.headers.get("x-openrouter-metadata") == "enabled"
        assert SYNTHETIC_KEY not in str(request.url)
        body = json.loads(request.content)
        assert set(body) == {"model", "messages", "temperature", "max_tokens", "provider"}
        assert body["model"] == MODEL_ID
        assert body["messages"] == [
            {"role": "system", "content": "Synthetic system instruction."},
            {"role": "user", "content": PROMPT_MARKER},
        ]
        assert body["temperature"] == pytest.approx(0.3)
        assert body["max_tokens"] == 80
        assert body["provider"] == {"allow_fallbacks": False, "require_parameters": True}
        assert "models" not in body
        assert "sort" not in body
        assert "order" not in body
        assert "max_price" not in body
        return httpx.Response(200, json=_payload())

    harness = _harness(handler)

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.text == "Synthetic OpenRouter reply."
        await provider.aclose()

    asyncio.run(run())
    assert len(harness.requests) == 1


def test_usage_request_id_finish_reason_and_allowlisted_metadata_are_normalized() -> None:
    harness = _harness(
        lambda _request: httpx.Response(
            200,
            json=_payload(),
            headers={"x-openrouter-request-id": "req-header-or"},
        )
    )

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.provider is ProviderName.OPENROUTER
        assert response.identity.requested_model_id == MODEL_ID
        assert response.identity.served_model_id == MODEL_ID
        assert response.identity.resolved_model_revision == "fp_synthetic_or_1"
        assert response.identity.provider_request_id == "req-header-or"
        assert response.usage.input_tokens == 8
        assert response.usage.output_tokens == 6
        assert response.usage.cached_tokens == 2
        assert response.usage.total_tokens == 14
        assert response.finish_reason is FinishReason.STOP
        assert response.evidence_source is EvidenceSource.MOCK_VERIFIED
        assert response.synthetic_cost is None
        assert response.routing_metadata is not None
        assert response.routing_metadata.attempt == 1
        assert response.routing_metadata.region == "iad"
        assert response.routing_metadata.selected_provider == "Groq"
        assert response.routing_metadata.selected_endpoint_model == MODEL_ID
        assert response.routing_metadata.available_endpoint_count == 1
        dumped = response.model_dump()
        assert "generation_time" not in str(dumped)
        assert "summary" not in str(dumped)
        assert "pipeline" not in str(dumped)
        await provider.aclose()

    asyncio.run(run())


def test_provider_reported_evidence_source_is_preserved_when_explicit() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))

    async def run() -> None:
        provider = OpenRouterProvider(
            _model(),
            SecretStr(SYNTHETIC_KEY),
            harness.base_url,
            client=harness.client(),
            evidence_source=EvidenceSource.PROVIDER_REPORTED,
        )
        response = await provider.execute(_request(), _model())
        assert response.evidence_source is EvidenceSource.PROVIDER_REPORTED
        await provider.aclose()

    asyncio.run(run())


def test_body_request_id_and_derived_total_are_normalized() -> None:
    payload = _payload()
    payload.pop("openrouter_metadata")
    payload["usage"].pop("total_tokens")
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.provider_request_id == "gen-synthetic-1"
        assert response.usage.total_tokens == 14
        assert response.routing_metadata is None
        await provider.aclose()

    asyncio.run(run())


def test_missing_served_and_provider_info_remains_unknown() -> None:
    payload = {
        "choices": [{"message": {"content": "Synthetic reply."}, "finish_reason": "stop"}],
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
        assert response.usage.total_tokens is None
        assert response.routing_metadata is None
        assert response.finish_reason is FinishReason.STOP
        await provider.aclose()

    asyncio.run(run())


def test_alias_resolution_is_accepted_when_selected_endpoint_matches_served_model() -> None:
    alias = "meta-llama/llama-3.1-8b-instruct-synthetic-alias"
    payload = _payload(model=alias)
    payload["openrouter_metadata"]["endpoints"]["available"][0]["model"] = alias
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.identity.requested_model_id == MODEL_ID
        assert response.identity.served_model_id == alias
        assert response.routing_metadata is not None
        assert response.routing_metadata.selected_endpoint_model == alias
        await provider.aclose()

    asyncio.run(run())


def test_unverified_served_model_mismatch_is_rejected() -> None:
    payload = _payload()
    payload.pop("openrouter_metadata")
    payload["model"] = "vendor/unexpected-model"
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is FailureCode.SERVED_MODEL_MISMATCH
        assert PROMPT_MARKER not in str(error.value)
        assert SYNTHETIC_KEY not in str(error.value)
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
    ],
)
def test_malformed_responses_are_sanitized(payload: dict[str, Any]) -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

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
        (402, FailureCode.PERMISSION_DENIED),
        (403, FailureCode.PERMISSION_DENIED),
        (404, FailureCode.UNKNOWN_MODEL),
        (408, FailureCode.TIMEOUT),
        (429, FailureCode.RATE_LIMITING),
        (503, FailureCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_http_status_failures_are_classified(status: int, expected: FailureCode) -> None:
    harness = _harness(
        lambda _request: httpx.Response(
            status,
            json={"error": {"code": "unrecognized", "message": f"sensitive {SYNTHETIC_KEY}"}},
            headers={"x-request-id": "req-error-or"},
        )
    )

    async def run() -> None:
        provider = _provider(harness)
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is expected
        assert error.value.error.status_code == status
        assert error.value.error.provider_request_id == "req-error-or"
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


@pytest.mark.parametrize("model_id", ["openrouter/auto", "auto", "openrouter/auto:fast"])
def test_auto_routers_are_rejected_before_transport(model_id: str) -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))
    auto_model = _model().model_copy(update={"provider_model_id": model_id})

    with pytest.raises(ProviderInvocationError) as error:
        OpenRouterProvider(
            auto_model, SecretStr(SYNTHETIC_KEY), harness.base_url, client=harness.client()
        )
    assert error.value.error.code is FailureCode.INVALID_REQUEST
    assert harness.requests == []


@pytest.mark.parametrize(
    "model_id",
    [f"{MODEL_ID},openai/gpt-oss-20b", "vendor/unlisted-model"],
)
def test_fallback_arrays_and_unregistered_models_are_rejected(model_id: str) -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))
    candidate = _model().model_copy(update={"provider_model_id": model_id})
    expected = FailureCode.INVALID_REQUEST if "," in model_id else FailureCode.UNKNOWN_MODEL

    with pytest.raises(ProviderInvocationError) as error:
        OpenRouterProvider(
            candidate, SecretStr(SYNTHETIC_KEY), harness.base_url, client=harness.client()
        )
    assert error.value.error.code is expected
    assert harness.requests == []


def test_execution_request_rejects_fallback_model_arrays() -> None:
    values = _request().model_dump()

    with pytest.raises(ValidationError):
        ExecutionRequest.model_validate({**values, "models": [MODEL_ID, "openai/gpt-oss-20b"]})


def test_missing_credential_is_rejected_before_transport() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))

    with pytest.raises(ProviderInvocationError) as error:
        OpenRouterProvider(_model(), None, harness.base_url, client=harness.client())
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
        provider = OpenRouterProvider(
            _model(), SecretStr(SYNTHETIC_KEY), harness.base_url, client=client
        )
        await provider.aclose()
        assert client.is_closed is False
        await client.aclose()

    asyncio.run(run())
