"""Unit tests for the controlled verification CLI."""

from __future__ import annotations

import json
from pathlib import Path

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
    assert main(["--mode", "local"]) == 1


def test_record_output_writes_once(tmp_path: Path) -> None:
    destination = tmp_path / "record.json"
    assert main(["--mode", "dry-run", "--record-output", str(destination)]) == 0
    assert destination.exists()
    first = json.loads(destination.read_text(encoding="utf-8"))
    assert first["execution_status"] == "dry_run"

    assert main(["--mode", "dry-run", "--record-output", str(destination)]) == 1
    assert json.loads(destination.read_text(encoding="utf-8")) == first


def test_resource_override_out_of_bounds_fails() -> None:
    assert main(["--mode", "dry-run", "--max-context-tokens", "100000"]) == 1
