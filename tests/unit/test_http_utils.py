"""Unit tests for destination-safe HTTPX adapter utilities."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from cortexroute.domain import (
    DestinationPolicyError,
    EvidenceSource,
    FailureCode,
    ProviderName,
)
from cortexroute.providers.errors import ProviderInvocationError
from cortexroute.providers.http_utils import (
    create_managed_client,
    error_from_response,
    extract_provider_request_id,
    failure_code_for_status,
    parse_json_response,
    validate_provider_url,
)
from cortexroute.registry import load_model_registry
from tests.support.http_adapters import HttpAdapterHarness

GROQ_BASE_URL = "https://api.groq.com/openai/v1/"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/"


def _json_handler(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"ok": True})


def _groq_spec() -> Any:
    return load_model_registry().get_provider(ProviderName.GROQ)


def _ollama_spec() -> Any:
    return load_model_registry().get_provider(ProviderName.OLLAMA)


def test_owned_client_sends_validated_request_and_closes(monkeypatch: Any) -> None:
    harness = HttpAdapterHarness(_groq_spec(), GROQ_BASE_URL, _json_handler)
    original_client = httpx.AsyncClient

    def mock_client(**kwargs: Any) -> httpx.AsyncClient:
        return original_client(transport=httpx.MockTransport(harness._handle), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)

    async def run() -> None:
        managed = create_managed_client(
            harness.provider_spec, harness.base_url, 5.0, default_headers={"X-Test": "enabled"}
        )
        assert managed.owns_client is True
        response = await managed.request(
            "POST", "chat/completions", json_body={"synthetic": "request"}
        )
        assert response.status_code == 200
        assert managed.client.follow_redirects is False
        assert managed.client._trust_env is False
        await managed.aclose()
        assert managed.client.is_closed is True

    asyncio.run(run())
    assert harness.destination() == "https://api.groq.com/openai/v1/chat/completions"


def test_caller_owned_client_is_not_closed() -> None:
    harness = HttpAdapterHarness(_groq_spec(), GROQ_BASE_URL, _json_handler)

    async def run() -> None:
        client = harness.client()
        managed = create_managed_client(harness.provider_spec, harness.base_url, 5.0, client=client)
        assert managed.owns_client is False
        response = await managed.request("GET", "models")
        assert response.status_code == 200
        await managed.aclose()
        assert client.is_closed is False
        await client.aclose()

    asyncio.run(run())


def test_redirect_response_is_returned_without_following() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://evil.example/token"})

    harness = HttpAdapterHarness(_groq_spec(), GROQ_BASE_URL, handler)

    async def run() -> None:
        managed = harness.managed_client()
        response = await managed.request("POST", "chat/completions", json_body={})
        assert response.status_code == 302
        await managed.client.aclose()

    asyncio.run(run())
    assert len(harness.requests) == 1
    assert harness.destination() == "https://api.groq.com/openai/v1/chat/completions"


@pytest.mark.parametrize(
    "path",
    ["https://evil.example/x", "//evil.example/x", "/api/../chat", "chat?key=value", "chat#frag"],
)
def test_request_rejects_unsafe_paths(path: str) -> None:
    harness = HttpAdapterHarness(_groq_spec(), GROQ_BASE_URL, _json_handler)

    async def run() -> None:
        managed = harness.managed_client()
        with pytest.raises(DestinationPolicyError):
            await managed.request("POST", path, json_body={})
        await managed.client.aclose()

    asyncio.run(run())
    assert harness.requests == []


def test_request_rejects_unsupported_method() -> None:
    harness = HttpAdapterHarness(_groq_spec(), GROQ_BASE_URL, _json_handler)

    async def run() -> None:
        managed = harness.managed_client()
        with pytest.raises(DestinationPolicyError):
            await managed.request("DELETE", "chat/completions")
        await managed.client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("spec_factory", "url"),
    [
        (lambda: _groq_spec(), "https://api.groq.com/openai/v1/chat/completions"),
        (lambda: _groq_spec(), "https://api.groq.com:443/openai/v1/chat/completions"),
        (lambda: _ollama_spec(), "http://127.0.0.1:11434/api/chat"),
        (lambda: _ollama_spec(), "http://[::1]:11434/api/chat"),
    ],
)
def test_exact_allowed_destinations_are_accepted(spec_factory: Any, url: str) -> None:
    validate_provider_url(url, spec_factory())


@pytest.mark.parametrize(
    ("spec_factory", "url"),
    [
        (lambda: _groq_spec(), "http://api.groq.com/openai/v1/chat/completions"),
        (lambda: _groq_spec(), "https://api.groq.com.evil/openai/v1/chat/completions"),
        (lambda: _groq_spec(), "https://api.groq.com:8443/openai/v1/chat/completions"),
        (lambda: _groq_spec(), "https://user:pass@api.groq.com/openai/v1/chat/completions"),
        (lambda: _groq_spec(), "https://api.groq.com/openai/v1/chat?key=secret"),
        (lambda: _groq_spec(), "https://api.groq.com/openai/../v2/chat"),
        (lambda: _groq_spec(), "https://api.groq.com:bad/openai/v1/chat"),
        (lambda: _ollama_spec(), "http://localhost:11435/api/chat"),
    ],
)
def test_non_exact_or_unsafe_destinations_are_rejected(spec_factory: Any, url: str) -> None:
    with pytest.raises(DestinationPolicyError):
        validate_provider_url(url, spec_factory())


def test_base_url_path_prefix_is_validated_before_requests() -> None:
    with pytest.raises(DestinationPolicyError):
        validate_provider_url("https://api.groq.com/v9/", _groq_spec(), require_path_prefix=True)


def test_injected_client_must_disable_redirects_and_proxies() -> None:
    clients = (
        httpx.AsyncClient(base_url=GROQ_BASE_URL, follow_redirects=True, trust_env=False),
        httpx.AsyncClient(base_url=GROQ_BASE_URL, follow_redirects=False, trust_env=True),
    )
    for client in clients:
        with pytest.raises(DestinationPolicyError):
            create_managed_client(_groq_spec(), GROQ_BASE_URL, 5.0, client=client)
        asyncio.run(client.aclose())


def test_closed_or_mismatched_injected_client_is_rejected() -> None:
    closed = httpx.AsyncClient(base_url=GROQ_BASE_URL, follow_redirects=False, trust_env=False)
    asyncio.run(closed.aclose())
    with pytest.raises(DestinationPolicyError):
        create_managed_client(_groq_spec(), GROQ_BASE_URL, 5.0, client=closed)

    mismatched = httpx.AsyncClient(
        base_url="https://api.groq.com/v9/", follow_redirects=False, trust_env=False
    )
    with pytest.raises(DestinationPolicyError):
        create_managed_client(_groq_spec(), GROQ_BASE_URL, 5.0, client=mismatched)
    asyncio.run(mismatched.aclose())


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_is_rejected(timeout: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        create_managed_client(_groq_spec(), GROQ_BASE_URL, timeout)


@pytest.mark.parametrize(
    ("exception", "expected_code"),
    [
        (httpx.TimeoutException("sensitive payload"), FailureCode.TIMEOUT),
        (httpx.ConnectError("sensitive payload"), FailureCode.CONNECTION_FAILURE),
        (httpx.NetworkError("sensitive payload"), FailureCode.CONNECTION_FAILURE),
        (httpx.ProtocolError("sensitive payload"), FailureCode.UNKNOWN_PROVIDER_ERROR),
    ],
)
def test_transport_exceptions_are_sanitized(
    exception: Exception, expected_code: FailureCode
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise exception

    harness = HttpAdapterHarness(_groq_spec(), GROQ_BASE_URL, handler)

    async def run() -> None:
        managed = harness.managed_client()
        with pytest.raises(ProviderInvocationError) as error:
            await managed.request("POST", "chat/completions", json_body={})
        assert error.value.error.code is expected_code
        assert "sensitive" not in str(error.value)
        await managed.client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, FailureCode.INVALID_REQUEST),
        (401, FailureCode.INVALID_CREDENTIAL),
        (403, FailureCode.PERMISSION_DENIED),
        (404, FailureCode.UNKNOWN_MODEL),
        (408, FailureCode.TIMEOUT),
        (413, FailureCode.INVALID_REQUEST),
        (422, FailureCode.INVALID_REQUEST),
        (429, FailureCode.RATE_LIMITING),
        (500, FailureCode.PROVIDER_UNAVAILABLE),
        (503, FailureCode.PROVIDER_UNAVAILABLE),
        (504, FailureCode.TIMEOUT),
        (402, FailureCode.UNKNOWN_PROVIDER_ERROR),
    ],
)
def test_status_mapping_is_conservative(status: int, expected: FailureCode) -> None:
    assert failure_code_for_status(status) is expected


def test_error_from_response_uses_allowlisted_header_only() -> None:
    response = httpx.Response(
        429,
        headers={"x-request-id": "req-safe-1", "authorization": "sensitive-secret"},
        text="sensitive response body",
    )

    error = error_from_response(response, evidence_source=EvidenceSource.MOCK_VERIFIED)

    assert error.error.code is FailureCode.RATE_LIMITING
    assert error.error.status_code == 429
    assert error.error.provider_request_id == "req-safe-1"
    assert error.error.evidence_source is EvidenceSource.MOCK_VERIFIED
    assert "sensitive" not in str(error)


def test_provider_request_id_header_is_strictly_validated() -> None:
    safe = httpx.Response(200, headers={"x-request-id": " req_safe-1 "})
    unsafe = httpx.Response(200, headers={"x-request-id": "secret?token=value"})

    assert extract_provider_request_id(safe) == "req_safe-1"
    assert extract_provider_request_id(unsafe) is None


def test_invalid_json_is_sanitized() -> None:
    response = httpx.Response(200, text="sensitive response body")

    with pytest.raises(ProviderInvocationError) as error:
        parse_json_response(response)

    assert error.value.error.code is FailureCode.INVALID_RESPONSE
    assert "sensitive" not in str(error.value)
