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
