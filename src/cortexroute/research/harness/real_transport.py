"""Controlled real HTTP transports for Stage 4B.4 empirical execution.

These transports are closed to approved endpoints/models and are only usable by
RealEmpiricalRunner when explicitly enabled with a valid real authorization.
No arbitrary URL/provider injection is allowed.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from cortexroute.domain import FailureCode, ProviderName
from cortexroute.research.harness.real_runner import (
    ControlledRealTransportBase,
    RealTransportRequest,
    RealTransportResponse,
)


def _json_headers(api_key: str | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _failure(
    code: FailureCode,
    reason: str,
    *,
    http_status: int | None = None,
    latency_ms: float | None = None,
) -> RealTransportResponse:
    return RealTransportResponse(
        success=False,
        failure_code=code,
        diagnostic_reason=reason[:500],
        http_status_code=http_status,
        latency_ms=latency_ms,
    )


class OllamaControlledTransport(ControlledRealTransportBase):
    """Controlled local Ollama transport (no API billing)."""

    def __init__(self, *, timeout_seconds: float = 120.0) -> None:
        self._timeout_seconds = timeout_seconds

    def send(self, request: RealTransportRequest) -> RealTransportResponse:
        if request.provider is not ProviderName.OLLAMA:
            return _failure(FailureCode.INVALID_REQUEST, "provider_not_ollama")
        if request.endpoint != "http://127.0.0.1:11434":
            return _failure(FailureCode.INVALID_REQUEST, "endpoint_not_allowed")
        url = request.endpoint.rstrip("/") + "/api/generate"
        options: dict[str, Any] = {
            "num_predict": request.max_output_tokens,
            "num_ctx": request.context_limit,
        }
        payload: dict[str, Any] = {
            "model": request.provider_model_id,
            "prompt": request.prompt,
            "stream": False,
            "options": options,
        }
        if request.keep_alive is not None:
            payload["keep_alive"] = request.keep_alive
        # Only send think when explicitly configured (qwen3 supports it; llama3.2 does not).
        if request.think is not None:
            payload["think"] = request.think
        started = time.perf_counter()
        try:
            with httpx.Client(
                timeout=request.timeout_seconds or self._timeout_seconds,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                resp = client.post(url, json=payload, headers=_json_headers())
        except httpx.TimeoutException as exc:
            return _failure(
                FailureCode.TIMEOUT,
                f"timeout:{type(exc).__name__}",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except httpx.HTTPError as exc:
            return _failure(
                FailureCode.PROVIDER_UNAVAILABLE,
                f"http_error:{type(exc).__name__}",
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        latency_ms = (time.perf_counter() - started) * 1000
        if 300 <= resp.status_code < 400:
            return _failure(
                FailureCode.INVALID_RESPONSE,
                f"unexpected_redirect_{resp.status_code}",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        if resp.status_code >= 400:
            if resp.status_code == 401:
                code = FailureCode.INVALID_CREDENTIAL
            elif resp.status_code == 403:
                code = FailureCode.PERMISSION_DENIED
            elif resp.status_code == 429:
                code = FailureCode.RATE_LIMITING
            elif resp.status_code < 500:
                code = FailureCode.INVALID_REQUEST
            else:
                code = FailureCode.PROVIDER_UNAVAILABLE
            return _failure(
                code,
                f"http_{resp.status_code}",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            return _failure(
                FailureCode.INVALID_RESPONSE,
                f"json_decode:{type(exc).__name__}",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        if not isinstance(data, dict):
            return _failure(
                FailureCode.INVALID_RESPONSE,
                "json_not_object",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        text = data.get("response")
        if not isinstance(text, str):
            return _failure(
                FailureCode.INVALID_RESPONSE,
                "missing_response_text",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        prompt_eval = data.get("prompt_eval_count")
        eval_count = data.get("eval_count")
        usage_prompt = prompt_eval if isinstance(prompt_eval, int) and prompt_eval >= 0 else None
        usage_completion = eval_count if isinstance(eval_count, int) and eval_count >= 0 else None
        model = data.get("model") if isinstance(data.get("model"), str) else None
        return RealTransportResponse(
            success=True,
            response_text=text,
            http_status_code=resp.status_code,
            usage_prompt=usage_prompt,
            usage_completion=usage_completion,
            provider_reported_cost_usd=None,
            actual_model_id=model,
            model_digest=None,
            latency_ms=latency_ms,
        )


class GroqControlledTransport(ControlledRealTransportBase):
    """Controlled Groq chat-completions transport.

    Requires explicit authorization/budget checks upstream. Caller must pass an
    API key via environment or constructor; key is never written to evidence.
    """

    def __init__(self, *, api_key: str, timeout_seconds: float = 60.0) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key required")
        self._api_key = api_key.strip()
        self._timeout_seconds = timeout_seconds

    def send(self, request: RealTransportRequest) -> RealTransportResponse:
        if request.provider is not ProviderName.GROQ:
            return _failure(FailureCode.INVALID_REQUEST, "provider_not_groq")
        if request.endpoint != "https://api.groq.com/openai/v1/chat/completions":
            return _failure(FailureCode.INVALID_REQUEST, "endpoint_not_allowed")
        payload = {
            "model": request.provider_model_id,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_completion_tokens": request.max_output_tokens,
            "temperature": 0,
        }
        started = time.perf_counter()
        try:
            with httpx.Client(
                timeout=request.timeout_seconds or self._timeout_seconds,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                resp = client.post(
                    request.endpoint, json=payload, headers=_json_headers(self._api_key)
                )
        except httpx.TimeoutException as exc:
            return _failure(
                FailureCode.TIMEOUT,
                f"timeout:{type(exc).__name__}",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except httpx.HTTPError as exc:
            return _failure(
                FailureCode.PROVIDER_UNAVAILABLE,
                f"http_error:{type(exc).__name__}",
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        latency_ms = (time.perf_counter() - started) * 1000
        parsed: dict[str, Any] | None = None
        try:
            raw = resp.json()
            if isinstance(raw, dict):
                parsed = raw
        except ValueError:
            parsed = None
        if 300 <= resp.status_code < 400:
            return _failure(
                FailureCode.INVALID_RESPONSE,
                f"unexpected_redirect_{resp.status_code}",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        if resp.status_code >= 400:
            if resp.status_code == 401:
                code = FailureCode.INVALID_CREDENTIAL
            elif resp.status_code == 403:
                code = FailureCode.PERMISSION_DENIED
            elif resp.status_code == 429:
                code = FailureCode.RATE_LIMITING
            elif resp.status_code < 500:
                code = FailureCode.INVALID_REQUEST
            else:
                code = FailureCode.PROVIDER_UNAVAILABLE
            # Groq spend limit block can surface as 400 blocked_api_access (docs).
            reason = f"http_{resp.status_code}"
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict) and isinstance(err.get("code"), str):
                    reason = f"http_{resp.status_code}:{err['code'][:80]}"
            return _failure(code, reason, http_status=resp.status_code, latency_ms=latency_ms)
        if not isinstance(parsed, dict):
            return _failure(
                FailureCode.INVALID_RESPONSE,
                "json_not_object",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        data_d: dict[str, Any] = parsed
        choices = data_d.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return _failure(
                FailureCode.INVALID_RESPONSE,
                "missing_choices",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            return _failure(
                FailureCode.INVALID_RESPONSE,
                "missing_message_content",
                http_status=resp.status_code,
                latency_ms=latency_ms,
            )
        usage_raw = data_d.get("usage")
        usage: dict[str, Any] = usage_raw if isinstance(usage_raw, dict) else {}
        prompt_t = usage.get("prompt_tokens")
        completion_t = usage.get("completion_tokens")
        usage_prompt = prompt_t if isinstance(prompt_t, int) and prompt_t >= 0 else None
        usage_completion = (
            completion_t if isinstance(completion_t, int) and completion_t >= 0 else None
        )
        actual_model = data_d.get("model") if isinstance(data_d.get("model"), str) else None
        return RealTransportResponse(
            success=True,
            response_text=message["content"],
            http_status_code=resp.status_code,
            usage_prompt=usage_prompt,
            usage_completion=usage_completion,
            provider_reported_cost_usd=None,
            actual_model_id=actual_model,
            model_digest=None,
            latency_ms=latency_ms,
        )
