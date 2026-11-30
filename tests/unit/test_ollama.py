"""Unit tests for the mock-verified Ollama chat adapter."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from cortexroute.domain import (
    ConversationMessage,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    MessageRole,
    ProviderName,
)
from cortexroute.providers import OllamaProvider, ProviderAdapter, ProviderInvocationError
from cortexroute.registry import load_model_registry
from tests.support.http_adapters import HttpAdapterHarness

MODEL_KEY = "ollama/llama3.2:latest"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/"
PROMPT_MARKER = "SyntheticOllamaMarker-3d91"


def _model() -> Any:
    return load_model_registry().get_model(MODEL_KEY)


def _request() -> ExecutionRequest:
    return ExecutionRequest(
        request_id="req-ollama-1",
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
        "model": "llama3.2:latest",
        "message": {"role": "assistant", "content": "Synthetic Ollama reply."},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 7,
        "eval_count": 5,
        "total_duration": 1_500_000_000,
        "load_duration": 200_000_000,
        "eval_duration": 300_000_000,
    }
    payload.update(overrides)
    return payload


def _harness(handler: Any) -> HttpAdapterHarness:
    spec = load_model_registry().get_provider(ProviderName.OLLAMA)
    return HttpAdapterHarness(spec, OLLAMA_BASE_URL, handler)


def test_ollama_adapter_satisfies_contract() -> None:
    provider = OllamaProvider(_model())

    assert isinstance(provider, ProviderAdapter)
    assert provider.provider_name == ProviderName.OLLAMA.value
    assert provider.health().configured is True
    assert provider.health().invocation_allowed is False
    assert provider.health().evidence_source is EvidenceSource.LOCALLY_OBSERVED
    assert provider.capabilities() == _model().capabilities
    asyncio.run(provider.aclose())


def test_non_streaming_chat_request_is_documented_and_exact() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:11434/api/chat"
        assert request.url.query == b""
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == "llama3.2:latest"
        assert body["stream"] is False
        assert body["options"] == {"temperature": 0.2, "num_predict": 64, "num_ctx": 2048}
        assert body["keep_alive"] == 0
        assert body["messages"] == [
            {"role": "system", "content": "Synthetic system instruction."},
            {"role": "user", "content": PROMPT_MARKER},
        ]
        return httpx.Response(200, json=_payload())

    harness = _harness(handler)

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        response = await provider.execute(_request(), _model())
        assert response.text == "Synthetic Ollama reply."
        await provider.aclose()

    asyncio.run(run())
    assert len(harness.requests) == 1


def test_usage_and_nanosecond_timing_are_normalized() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        response = await provider.execute(_request(), _model())
        assert response.identity.provider is ProviderName.OLLAMA
        assert response.identity.requested_model_id == "llama3.2:latest"
        assert response.identity.served_model_id == "llama3.2:latest"
        assert response.identity.resolved_model_revision is None
        assert response.identity.provider_request_id is None
        assert response.usage.input_tokens == 7
        assert response.usage.output_tokens == 5
        assert response.usage.cached_tokens is None
        assert response.usage.total_tokens == 12
        assert response.timing.provider_reported_total_ms == pytest.approx(1500.0)
        assert response.timing.provider_reported_load_ms == pytest.approx(200.0)
        assert response.timing.provider_reported_eval_ms == pytest.approx(300.0)
        assert response.timing.synthetic_provider_latency_ms is None
        assert response.timing.software_duration_ms >= 0
        assert response.finish_reason is FinishReason.STOP
        assert response.evidence_source is EvidenceSource.MOCK_VERIFIED
        assert response.synthetic_cost is None
        await provider.aclose()

    asyncio.run(run())


def test_optional_metadata_stays_none() -> None:
    payload = {"model": "llama3.2:latest", "message": {"content": "Synthetic reply."}}
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        response = await provider.execute(_request(), _model())
        assert response.usage.input_tokens is None
        assert response.usage.output_tokens is None
        assert response.usage.total_tokens is None
        assert response.timing.provider_reported_total_ms is None
        assert response.timing.provider_reported_load_ms is None
        assert response.timing.provider_reported_eval_ms is None
        assert response.finish_reason is FinishReason.UNKNOWN
        await provider.aclose()

    asyncio.run(run())


def test_length_finish_reason_is_mapped() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload(done_reason="length")))

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        response = await provider.execute(_request(), _model())
        assert response.finish_reason is FinishReason.LENGTH
        await provider.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "payload",
    [
        {"message": {"content": ""}},
        {"message": {"content": ["not", "text"]}},
        {"message": "not-an-object"},
        {},
        {"model": "other-model", "message": {"content": "Synthetic reply."}},
    ],
)
def test_malformed_or_mismatched_responses_are_sanitized(payload: dict[str, Any]) -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=payload))

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code in {
            FailureCode.INVALID_RESPONSE,
            FailureCode.SERVED_MODEL_MISMATCH,
        }
        assert error.value.error.evidence_source is EvidenceSource.MOCK_VERIFIED
        assert PROMPT_MARKER not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


def test_http_status_failure_is_sanitized() -> None:
    harness = _harness(lambda _request: httpx.Response(404, text="sensitive local error body"))

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        with pytest.raises(ProviderInvocationError) as error:
            await provider.execute(_request(), _model())
        assert error.value.error.code is FailureCode.UNKNOWN_MODEL
        assert error.value.error.status_code == 404
        assert "sensitive" not in str(error.value)
        await provider.aclose()

    asyncio.run(run())


def test_wrong_model_provider_is_rejected_before_transport() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))
    wrong_model = load_model_registry().get_model("simulation/mock-echo-v1")

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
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
        provider = OllamaProvider(_model(), harness.base_url, client=client)
        await provider.aclose()
        assert client.is_closed is False
        await client.aclose()

    asyncio.run(run())


def test_inspect_model_reads_digest_and_loaded_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2:latest",
                    "digest": "digest-123",
                    "model_info": {"llama.context_length": 131072},
                },
            )
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "llama3.2:latest"}, {"name": "qwen3:8b"}]},
            )
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "llama3.2:latest", "digest": "digest-123"},
                        {"name": "qwen3:8b", "digest": "digest-456"},
                    ]
                },
            )
        return httpx.Response(404)

    harness = _harness(handler)

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        inspection = await provider.inspect_model()
        assert inspection.model_name == "llama3.2:latest"
        assert inspection.digest == "digest-123"
        assert inspection.context_length == 131072
        assert inspection.loaded_models == ("llama3.2:latest", "qwen3:8b")
        await provider.aclose()

    asyncio.run(run())


def test_inspect_model_rejects_malformed_digest() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model": "llama3.2:latest"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "llama3.2:latest", "digest": "bad digest"}]},
            )
        return httpx.Response(404)

    harness = _harness(handler)

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        with pytest.raises(ProviderInvocationError) as error:
            await provider.inspect_model()
        assert error.value.error.code is FailureCode.INVALID_RESPONSE
        await provider.aclose()

    asyncio.run(run())


def test_inspect_model_rejects_ambiguous_model_identity() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model": "llama3.2:latest"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "llama3.2:latest", "digest": "digest-1"},
                        {"name": "llama3.2:latest", "digest": "digest-2"},
                    ]
                },
            )
        return httpx.Response(404)

    harness = _harness(handler)

    async def run() -> None:
        provider = OllamaProvider(_model(), harness.base_url, client=harness.client())
        with pytest.raises(ProviderInvocationError) as error:
            await provider.inspect_model()
        assert error.value.error.code is FailureCode.INVALID_RESPONSE
        await provider.aclose()

    asyncio.run(run())
