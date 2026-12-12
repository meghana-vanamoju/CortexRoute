# mypy: ignore-errors
# mypy: disable-error-code="no-untyped-def"
from __future__ import annotations

import httpx
import pytest

from cortexroute.domain import FailureCode, ProviderName
from cortexroute.research.harness.real_runner import RealTransportRequest
from cortexroute.research.harness.real_transport import (
    GroqControlledTransport,
    OllamaControlledTransport,
)


class _FakeClient:
    def __init__(self, response=None, exc=None, capture=None):
        self._response = response
        self._exc = exc
        self.capture = capture if capture is not None else {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url, *, json=None, headers=None):
        self.capture["url"] = url
        self.capture["json"] = json
        self.capture["headers"] = headers
        if self._exc is not None:
            raise self._exc
        return self._response


def _req(
    *, provider=ProviderName.OLLAMA, endpoint="http://127.0.0.1:11434", model="llama3.2:latest"
):
    return RealTransportRequest(
        observation_id="obs-1",
        experiment_id="exp-1",
        query_id="q1",
        model_key=f"{provider.value}/{model}" if "/" not in model else model,
        provider=provider,
        provider_model_id=model,
        endpoint=endpoint,
        prompt="hello",
        max_output_tokens=128,
        timeout_seconds=30.0,
    )


def test_ollama_success(monkeypatch):
    cap = {}
    resp = httpx.Response(
        200,
        json={
            "response": "ok",
            "prompt_eval_count": 3,
            "eval_count": 2,
            "model": "llama3.2:latest",
        },
    )
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: (cap.setdefault("kwargs", kw), _FakeClient(response=resp, capture=cap))[1],
    )
    t = OllamaControlledTransport()
    out = t.send(_req())
    assert out.success is True
    assert out.response_text == "ok"
    assert out.usage_prompt == 3
    assert out.usage_completion == 2
    assert out.actual_model_id == "llama3.2:latest"
    assert cap["url"] == "http://127.0.0.1:11434/api/generate"
    assert cap["json"]["options"]["num_predict"] == 128
    assert cap["kwargs"]["follow_redirects"] is False


def test_ollama_rejects_bad_endpoint():
    t = OllamaControlledTransport()
    out = t.send(_req(endpoint="http://evil.example"))
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_REQUEST


def test_ollama_malformed_json(monkeypatch):
    resp = httpx.Response(200, content=b"not-json")
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = OllamaControlledTransport().send(_req())
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_RESPONSE


def test_ollama_missing_usage(monkeypatch):
    resp = httpx.Response(200, json={"response": "ok"})
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = OllamaControlledTransport().send(_req())
    assert out.success is True
    assert out.usage_prompt is None
    assert out.usage_completion is None


def test_ollama_http_500(monkeypatch):
    resp = httpx.Response(500, json={"error": "boom"})
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = OllamaControlledTransport().send(_req())
    assert out.success is False
    assert out.failure_code == FailureCode.PROVIDER_UNAVAILABLE


def test_ollama_timeout(monkeypatch):
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(exc=httpx.ReadTimeout("t")))
    out = OllamaControlledTransport().send(_req())
    assert out.success is False
    assert out.failure_code == FailureCode.TIMEOUT


def test_groq_success(monkeypatch):
    cap = {}
    resp = httpx.Response(
        200,
        json={
            "model": "openai/gpt-oss-20b",
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        },
    )
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: (cap.setdefault("kwargs", kw), _FakeClient(response=resp, capture=cap))[1],
    )
    t = GroqControlledTransport(api_key="secret-key")
    out = t.send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is True
    assert out.response_text == "hi"
    assert out.usage_prompt == 10
    assert out.usage_completion == 4
    assert out.actual_model_id == "openai/gpt-oss-20b"
    assert cap["headers"]["Authorization"] == "Bearer secret-key"
    assert cap["json"]["max_completion_tokens"] == 128
    assert cap["json"]["temperature"] == 0
    assert cap["kwargs"]["follow_redirects"] is False
    # credential must not appear in response fields
    assert "secret-key" not in str(out)


def test_groq_rejects_bad_endpoint():
    t = GroqControlledTransport(api_key="k")
    out = t.send(
        _req(
            provider=ProviderName.GROQ, endpoint="https://evil.example", model="openai/gpt-oss-20b"
        )
    )
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_REQUEST


def test_groq_401(monkeypatch):
    resp = httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "bad"}})
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = GroqControlledTransport(api_key="k").send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_CREDENTIAL
    assert out.http_status_code == 401


def test_groq_redirect_rejected(monkeypatch):
    resp = httpx.Response(302, headers={"location": "https://evil.example"}, content=b"")
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = GroqControlledTransport(api_key="k").send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_RESPONSE


def test_ollama_redirect_rejected(monkeypatch):
    resp = httpx.Response(302, headers={"location": "http://evil.example"}, content=b"")
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = OllamaControlledTransport().send(_req())
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_RESPONSE


def test_groq_429(monkeypatch):
    resp = httpx.Response(429, json={"error": {"code": "rate_limit_exceeded", "message": "slow"}})
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = GroqControlledTransport(api_key="k").send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is False
    assert out.failure_code == FailureCode.RATE_LIMITING


def test_groq_5xx(monkeypatch):
    resp = httpx.Response(503, json={"error": {"code": "service_unavailable", "message": "down"}})
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = GroqControlledTransport(api_key="k").send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is False
    assert out.failure_code == FailureCode.PROVIDER_UNAVAILABLE


def test_groq_malformed_json(monkeypatch):
    resp = httpx.Response(200, content=b"{")
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = GroqControlledTransport(api_key="k").send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is False
    assert out.failure_code == FailureCode.INVALID_RESPONSE


def test_groq_missing_usage(monkeypatch):
    resp = httpx.Response(
        200, json={"model": "openai/gpt-oss-20b", "choices": [{"message": {"content": "hi"}}]}
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(response=resp))
    out = GroqControlledTransport(api_key="k").send(
        _req(
            provider=ProviderName.GROQ,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            model="openai/gpt-oss-20b",
        )
    )
    assert out.success is True
    assert out.usage_prompt is None
    assert out.usage_completion is None


def test_groq_requires_key():
    with pytest.raises(ValueError):
        GroqControlledTransport(api_key="")
