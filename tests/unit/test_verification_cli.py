"""Unit tests for the controlled verification CLI."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import httpx
import pytest

from cortexroute.verification.cli import main


def test_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_simulation_mode_succeeds() -> None:
    assert main(["--mode", "simulation"]) == 0


def test_dry_run_does_not_execute() -> None:
    assert main(["--mode", "dry-run"]) == 0


def test_dry_run_with_explicit_model_succeeds() -> None:
    assert (
        main(["--mode", "dry-run", "--provider", "ollama", "--model", "ollama/llama3.2:latest"])
        == 0
    )


def test_invalid_model_fails_closed() -> None:
    assert main(["--mode", "dry-run", "--model", "ollama/not-registered"]) == 1


def test_cloud_provider_fails_closed() -> None:
    assert (
        main(["--mode", "dry-run", "--provider", "groq", "--model", "ollama/llama3.2:latest"]) == 1
    )


def test_unauthorized_local_fails_closed() -> None:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = main(["--mode", "local"])
    assert result == 1
    text = output.getvalue()
    assert "verification_error=PolicyRejectionError" in text


def test_record_output_writes_once(tmp_path: Path) -> None:
    destination = tmp_path / "record.json"
    assert main(["--mode", "dry-run", "--record-output", str(destination)]) == 0
    assert destination.exists()
    first = json.loads(destination.read_text(encoding="utf-8"))
    assert first["execution_status"] == "dry_run"
    assert first["adapter_invoked"] is False

    assert main(["--mode", "dry-run", "--record-output", str(destination)]) == 1
    assert json.loads(destination.read_text(encoding="utf-8")) == first


def test_resource_override_out_of_bounds_fails() -> None:
    assert main(["--mode", "dry-run", "--max-context-tokens", "100000"]) == 1


def test_authorized_local_uses_production_wiring_and_one_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model": "llama3.2:latest", "digest": None})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2:latest",
                    "message": {"content": "OK"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 3,
                    "eval_count": 1,
                },
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434/",
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
        trust_env=False,
    )
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = main(
            [
                "--mode",
                "local",
                "--local-authorized",
                "--provider",
                "ollama",
                "--model",
                "ollama/llama3.2:latest",
                "--min-available-ram-mib",
                "2048",
            ],
            client=client,
        )
    text = output.getvalue()
    assert result == 0, text
    chat_requests = [request for request in requests if request.url.path == "/api/chat"]
    assert len(chat_requests) == 1
    body = json.loads(chat_requests[0].content)
    assert body["stream"] is False
    assert body["keep_alive"] == 0
    assert body["options"]["num_predict"] == 64
    assert body["options"]["num_ctx"] == 2048
    assert body["messages"][0]["content"] == "Reply with exactly: OK"
    assert "adapter_invoked=True" in text
    assert "invoked=True" in text
    assert "http_request_dispatched=True" in text
    assert "response_received=True" in text
    assert "successful_inference=True" in text
    assert "diagnostic_reason=none" in text


def test_authorized_openrouter_uses_production_wiring_and_one_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    synthetic_key = "synthetic-openrouter-key-no-credential"
    monkeypatch.setenv("OPENROUTER_API_KEY", synthetic_key)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"x-openrouter-request-id": "req-mock-openrouter"},
            json={
                "id": "gen-mock-openrouter",
                "object": "chat.completion",
                "model": "google/gemma-4-26b-a4b-it:free",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
                "openrouter_metadata": {
                    "requested": "google/gemma-4-26b-a4b-it:free",
                    "strategy": "direct",
                    "region": "iad",
                    "attempt": 1,
                    "is_byok": False,
                    "endpoints": {
                        "total": 1,
                        "available": [
                            {
                                "provider": "Google AI Studio",
                                "model": "google/gemma-4-26b-a4b-it:free",
                                "selected": True,
                            }
                        ],
                    },
                },
            },
        )

    client = httpx.AsyncClient(
        base_url="https://openrouter.ai/api/v1/",
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
        trust_env=False,
    )
    record_path = tmp_path / "openrouter-record.json"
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
                    "openrouter/google/gemma-4-26b-a4b-it:free",
                    "--max-authorized-cost-usd",
                    "0.001",
                    "--max-output-tokens",
                    "64",
                    "--max-input-characters",
                    "512",
                    "--timeout-seconds",
                    "30",
                    "--record-output",
                    str(record_path),
                ],
                client=client,
            )
    finally:
        import asyncio

        asyncio.run(client.aclose())

    text = output.getvalue()
    assert result == 0, text
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {synthetic_key}"
    assert request.headers["x-openrouter-metadata"] == "enabled"
    timeout = request.extensions.get("timeout")
    assert timeout is not None
    assert all(timeout[name] <= 30.0 for name in ("connect", "read", "write", "pool"))
    body = json.loads(request.content)
    assert body["model"] == "google/gemma-4-26b-a4b-it:free"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 64
    assert body["messages"][0]["content"] == "Reply with exactly: OK"
    assert body["provider"]["only"] == ["google-ai-studio"]
    assert body["provider"]["allow_fallbacks"] is False
    assert body["provider"]["require_parameters"] is True
    assert set(body) == {"model", "messages", "temperature", "max_tokens", "provider"}
    assert "stream" not in body
    assert "tools" not in body
    assert "plugins" not in body
    assert "reasoning" not in body
    assert "max_price" not in body
    assert "sort" not in body
    assert "order" not in body
    assert "models" not in body

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["requested_provider"] == "openrouter"
    assert record["requested_model_key"] == "openrouter/google/gemma-4-26b-a4b-it:free"
    assert record["requested_model_id"] == "google/gemma-4-26b-a4b-it:free"
    assert record["reported_served_model_id"] == "google/gemma-4-26b-a4b-it:free"
    assert record["adapter_invoked"] is True
    assert record["http_request_dispatched"] is True
    assert record["response_received"] is True
    assert record["successful_inference"] is True
    assert record["diagnostic_reason"] is None
    assert record["usage"] == {
        "input_tokens": 12,
        "output_tokens": 1,
        "total_tokens": 13,
        "cached_tokens": None,
        "thinking_tokens": None,
    }
    assert record["estimated_max_cost"]["amount"] == "0.000000"
    assert record["estimated_max_cost"]["source"] == "estimated"
    assert record["cost"]["amount"] == "0.000000"
    assert record["cost"]["source"] == "estimated"
    assert record["cost_evidence_source"] == "provider-reported"
    assert record["evidence_classification"] == "inference-verified"
    assert synthetic_key not in text
    assert synthetic_key not in json.dumps(record)
    assert "Reply with exactly: OK" not in text
    assert "Reply with exactly: OK" not in json.dumps(record)
