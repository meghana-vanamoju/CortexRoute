"""Focused regression tests for controlled OpenRouter cloud verification."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from cortexroute.domain import (
    ConversationMessage,
    ExecutionRequest,
    FailureCode,
    MessageRole,
    PolicyRejectionError,
    ProviderName,
)
from cortexroute.providers import (
    OpenRouterProvider,
    ProviderInvocationError,
)
from cortexroute.providers.openrouter import (
    GOOGLE_AI_STUDIO_PROVIDER_NAME,
    GOOGLE_AI_STUDIO_PROVIDER_SLUG,
)
from cortexroute.registry import load_model_registry, load_pricing_snapshot
from cortexroute.verification import VerificationMode, VerificationPolicy
from cortexroute.verification.cli import main
from tests.support.http_adapters import HttpAdapterHarness

MODEL_KEY = "openrouter/google/gemma-4-26b-a4b-it:free"
MODEL_ID = "google/gemma-4-26b-a4b-it:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/"
SYNTHETIC_KEY = "synthetic-openrouter-key-no-credential"
PROMPT = "Reply with exactly: OK"


def _model() -> Any:
    return load_model_registry().get_model(MODEL_KEY)


def _request() -> ExecutionRequest:
    return ExecutionRequest(
        request_id="req-openrouter-free-1",
        model_key=MODEL_KEY,
        messages=(ConversationMessage(role=MessageRole.USER, content=PROMPT),),
        temperature=0.0,
        max_output_tokens=64,
    )


def _payload(
    *,
    served_model: str = MODEL_ID,
    selected_provider: str | None = GOOGLE_AI_STUDIO_PROVIDER_NAME,
    attempt: int = 1,
) -> dict[str, Any]:
    available: list[dict[str, Any]] = []
    if selected_provider is not None:
        available.append(
            {
                "provider": selected_provider,
                "model": served_model,
                "selected": True,
            }
        )
    return {
        "id": "gen-mock-openrouter-free",
        "model": served_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "OK"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
        "openrouter_metadata": {
            "requested": MODEL_ID,
            "strategy": "direct",
            "region": "iad",
            "attempt": attempt,
            "is_byok": False,
            "endpoints": {"total": 1, "available": available},
        },
    }


def _harness(handler: Any) -> HttpAdapterHarness:
    spec = load_model_registry().get_provider(ProviderName.OPENROUTER)
    return HttpAdapterHarness(spec, OPENROUTER_BASE_URL, handler)


def _pinned_provider(harness: HttpAdapterHarness) -> OpenRouterProvider:
    return OpenRouterProvider(
        _model(),
        SecretStr(SYNTHETIC_KEY),
        harness.base_url,
        client=harness.client(),
        pinned_provider=GOOGLE_AI_STUDIO_PROVIDER_SLUG,
        expected_provider_name=GOOGLE_AI_STUDIO_PROVIDER_NAME,
    )


def _run_pinned(handler: Any) -> None:
    harness = _harness(handler)

    async def execute() -> None:
        provider = _pinned_provider(harness)
        await provider.execute(_request(), _model())
        await provider.aclose()

    asyncio.run(execute())


def _snapshot_path(
    tmp_path: Path,
    *,
    input_price: str | None,
    output_price: str | None,
    evidence_class: str = "documentation-verified",
) -> Path:
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "cortexroute"
        / "registry"
        / "resources"
        / "pricing-snapshot.v1.json"
    )
    document = json.loads(source.read_text(encoding="utf-8"))
    for entry in document["entries"]:
        if entry["model_key"] == MODEL_KEY:
            entry["input_price_per_1m_usd"] = input_price
            entry["output_price_per_1m_usd"] = output_price
            entry["evidence_class"] = evidence_class
            break
    else:  # pragma: no cover - packaged snapshot always contains the model
        raise AssertionError("OpenRouter pricing entry missing from packaged snapshot")
    destination = tmp_path / "openrouter-pricing-snapshot.json"
    destination.write_text(json.dumps(document), encoding="utf-8")
    return destination


def test_openrouter_allowlist_pair() -> None:
    snapshot = load_pricing_snapshot()
    entry = snapshot.get("openrouter", MODEL_KEY)
    assert entry is not None
    assert snapshot.is_usable(entry) is True
    assert entry.input_price_per_1m_usd == Decimal("0")
    assert entry.output_price_per_1m_usd == Decimal("0")


def test_openrouter_zero_price_policy_executes() -> None:
    from datetime import UTC, datetime

    policy = VerificationPolicy(
        mode=VerificationMode.CLOUD,
        provider=ProviderName.OPENROUTER,
        model_key=MODEL_KEY,
        cloud_authorized=True,
        cloud_credential_available=True,
        max_authorized_cost_usd=Decimal("0.001"),
        verified_input_price_per_1m_usd=Decimal("0"),
        verified_output_price_per_1m_usd=Decimal("0"),
        pricing_source_url="https://openrouter.ai/api/v1/models",
        pricing_verified_at=datetime.now(UTC),
        timeout_seconds=30.0,
        max_output_tokens=64,
        max_input_characters=512,
    )
    assert policy.executes is True
    assert policy.provider is ProviderName.OPENROUTER


def test_exact_authorization_pairing_rejects_cross_provider_model() -> None:
    from datetime import UTC, datetime

    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.CLOUD,
            provider=ProviderName.GROQ,
            model_key=MODEL_KEY,
            cloud_authorized=True,
            cloud_credential_available=True,
            max_authorized_cost_usd=Decimal("0.001"),
            verified_input_price_per_1m_usd=Decimal("0"),
            verified_output_price_per_1m_usd=Decimal("0"),
            pricing_source_url="https://openrouter.ai/api/v1/models",
            pricing_verified_at=datetime.now(UTC),
        )


def test_historical_llama_rejected_for_openrouter() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.CLOUD,
            provider=ProviderName.OPENROUTER,
            model_key="groq/llama-3.1-8b-instant",
            cloud_authorized=True,
            cloud_credential_available=True,
            max_authorized_cost_usd=Decimal("0.001"),
        )


def test_pinned_upstream_slug_and_restrictions_are_sent_exactly() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_payload())

    _run_pinned(handler)

    assert len(requests) == 1
    body = json.loads(requests[0].content)
    assert body["model"] == MODEL_ID
    assert body["provider"] == {
        "only": [GOOGLE_AI_STUDIO_PROVIDER_SLUG],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert set(body) == {"model", "messages", "temperature", "max_tokens", "provider"}
    assert requests[0].headers["authorization"] == f"Bearer {SYNTHETIC_KEY}"
    assert requests[0].headers["x-openrouter-metadata"] == "enabled"


def test_pinned_upstream_display_name_is_accepted() -> None:
    harness = _harness(lambda _request: httpx.Response(200, json=_payload()))

    async def run() -> None:
        provider = _pinned_provider(harness)
        response = await provider.execute(_request(), _model())
        assert response.text == "OK"
        assert response.routing_metadata is not None
        assert response.routing_metadata.selected_provider == GOOGLE_AI_STUDIO_PROVIDER_NAME
        assert response.routing_metadata.selected_endpoint_model == MODEL_ID
        assert response.identity.served_model_id == MODEL_ID
        assert response.usage.input_tokens == 12
        assert response.usage.output_tokens == 1
        assert response.usage.total_tokens == 13
        await provider.aclose()

    asyncio.run(run())


def test_pinned_upstream_mismatch_is_rejected() -> None:
    with pytest.raises(ProviderInvocationError) as error:
        _run_pinned(
            lambda _request: httpx.Response(200, json=_payload(selected_provider="Google Vertex"))
        )
    assert error.value.error.code is FailureCode.SERVED_MODEL_MISMATCH
    assert SYNTHETIC_KEY not in str(error.value)
    assert PROMPT not in str(error.value)


def test_missing_provider_identity_is_rejected() -> None:
    payload = _payload(selected_provider=None)
    payload.pop("openrouter_metadata")
    with pytest.raises(ProviderInvocationError) as error:
        _run_pinned(lambda _request: httpx.Response(200, json=payload))
    assert error.value.error.code is FailureCode.SERVED_MODEL_MISMATCH


def test_served_model_mismatch_is_rejected() -> None:
    with pytest.raises(ProviderInvocationError) as error:
        _run_pinned(
            lambda _request: httpx.Response(
                200, json=_payload(served_model="google/gemma-4-31b-it:free")
            )
        )
    assert error.value.error.code is FailureCode.SERVED_MODEL_MISMATCH


def test_fallback_attempt_is_rejected() -> None:
    with pytest.raises(ProviderInvocationError) as error:
        _run_pinned(lambda _request: httpx.Response(200, json=_payload(attempt=2)))
    assert error.value.error.code is FailureCode.SERVED_MODEL_MISMATCH


@pytest.mark.parametrize(
    ("input_price", "output_price", "evidence_class"),
    [
        ("0.01", "0", "documentation-verified"),
        (None, None, "documentation-unavailable"),
    ],
)
def test_nonzero_or_unknown_price_is_rejected_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    input_price: str | None,
    output_price: str | None,
    evidence_class: str,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", SYNTHETIC_KEY)
    snapshot = _snapshot_path(
        tmp_path,
        input_price=input_price,
        output_price=output_price,
        evidence_class=evidence_class,
    )
    requests: list[httpx.Request] = []

    def capture(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={})

    client = httpx.AsyncClient(
        base_url=OPENROUTER_BASE_URL,
        transport=httpx.MockTransport(capture),
        follow_redirects=False,
        trust_env=False,
    )
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            result = main(
                [
                    "--mode",
                    "cloud",
                    "--cloud-authorized",
                    "--provider",
                    "openrouter",
                    "--model",
                    MODEL_KEY,
                    "--max-authorized-cost-usd",
                    "0.001",
                    "--pricing-snapshot",
                    str(snapshot),
                ],
                client=client,
            )
    finally:
        asyncio.run(client.aclose())

    assert result == 1
    assert "verification_error=PolicyRejectionError" in output.getvalue()
    assert requests == []
