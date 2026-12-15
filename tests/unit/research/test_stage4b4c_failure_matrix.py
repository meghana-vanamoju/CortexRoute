# mypy: ignore-errors
# ruff: noqa: E402
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

from cortexroute.research.harness.manifest_binding import ExperimentInputBinding
from cortexroute.research.harness.real_authorization import ResearchRealExecutionAuthorization
from cortexroute.research.schemas.manifest import ExperimentManifest
from cortexroute.research.storage import EvidenceStorageError

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "research_verification.py"
spec = importlib.util.spec_from_file_location("research_verification", SCRIPT)
rv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rv
spec.loader.exec_module(rv)  # type: ignore[union-attr]

from tests.unit.research.test_stage4b4_verification_cli import _Client, _make_test_auth


def _prepare(out: Path) -> None:
    args = type("A", (), {})()
    args.out_dir = str(out)
    args.experiment_id = "exp-v"
    args.binding_id = "bind-v"
    args.git_commit = "abc1234"
    args.dataset_version = "pilot-v1"
    args.model_key = "ollama/llama3.2:latest"
    args.model_digest = "sha256:a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
    args.max_output_tokens = 32
    args.timeout_seconds = 120.0
    args.allow_larger_output = False
    args.resource_policy_ref = "rp-v1"
    args.approval_id_placeholder = "PENDING-OWNER-APPROVAL"
    args.approver_placeholder = "PENDING-OWNER"
    args.frozen_pilot_queries = None
    args.frozen_pilot_annotations = None
    args.frozen_pilot_provenance = None
    args.frozen_pilot_report = None
    assert rv.cmd_prepare(args) == 0


def _write_auth(out: Path, evidence_root: Path) -> None:
    manifest = ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = ExperimentInputBinding.model_validate(json.loads((out / "binding.json").read_text()))
    auth = _make_test_auth(manifest, binding, evidence_root)
    policy = rv.AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    payload = auth.model_dump(mode="json")
    payload["accounting_policy_sha256"] = policy.checksum_sha256
    payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = ResearchRealExecutionAuthorization.model_validate(
        payload, context={"skip_checksum": True}
    )
    payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = ResearchRealExecutionAuthorization.model_validate(payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")


def test_execute_blocks_unsafe_evidence_root_perms_zero_dispatch(
    tmp_path: Path, monkeypatch
) -> None:
    """Unsafe evidence-root permissions are rejected by CLI; no inference POST dispatched."""
    out = tmp_path / "out"
    _prepare(out)
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    _write_auth(out, evidence_root)

    bad_root = (tmp_path / "bad-root").resolve()
    bad_root.mkdir(mode=0o755)  # too permissive

    calls = {"get": 0, "post": 0}

    class NoContact(_Client):
        def get(self, *a, **k):
            calls["get"] += 1
            return super().get(*a, **k)

        def post(self, *a, **k):
            calls["post"] += 1
            raise AssertionError("no dispatch expected")

    monkeypatch.setattr(httpx, "Client", NoContact)

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = str(out / "manifest.json")
    ex.binding = str(out / "binding.json")
    ex.authorization = str(out / "auth.json")
    ex.dataset_dir = str(out)
    ex.evidence_root = str(bad_root)
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "test-runner-code"
    ex.runner_config_identity = "test-runner-config"

    with pytest.raises((EvidenceStorageError, SystemExit)) as exc:
        rv.cmd_execute(ex)
    msg = str(exc.value).lower()
    assert "permiss" in msg or "evidence" in msg
    # identity GET may occur before root validation in CLI order; inference POST must not.
    assert calls["post"] == 0


def test_execute_blocks_binding_hash_mismatch_zero_dispatch(tmp_path: Path, monkeypatch) -> None:
    """Tampered binding (hash mismatch vs auth) is refused before identity check/dispatch."""
    out = tmp_path / "out"
    _prepare(out)
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    _write_auth(out, evidence_root)

    # tamper binding but keep max_total_requests=1 so we hit hash-mismatch check (not count guard)
    from cortexroute.research.ids import record_checksum as _rc

    b = json.loads((out / "binding.json").read_text())
    b["resource_policy_ref"] = "tampered-policy"
    b["checksum_sha256"] = "0" * 64
    bobj = ExperimentInputBinding.model_validate(b, context={"skip_checksum": True})
    b["checksum_sha256"] = _rc(bobj.model_dump(mode="json"))
    (out / "binding.json").write_text(json.dumps(b), encoding="utf-8")

    calls = {"get": 0, "post": 0}

    class NoContact(_Client):
        def get(self, *a, **k):
            calls["get"] += 1
            return super().get(*a, **k)

        def post(self, *a, **k):
            calls["post"] += 1
            raise AssertionError("no dispatch expected")

    monkeypatch.setattr(httpx, "Client", NoContact)

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = str(out / "manifest.json")
    ex.binding = str(out / "binding.json")
    ex.authorization = str(out / "auth.json")
    ex.dataset_dir = str(out)
    ex.evidence_root = str(evidence_root)
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "test-runner-code"
    ex.runner_config_identity = "test-runner-config"

    with pytest.raises(SystemExit) as exc:
        rv.cmd_execute(ex)
    assert "binding hash mismatch" in str(exc.value).lower()
    # hash check is before identity GET and before dispatch
    assert calls["get"] == 0
    assert calls["post"] == 0


def test_execute_blocks_manifest_hash_mismatch_zero_dispatch(tmp_path: Path, monkeypatch) -> None:
    """Manifest hash mismatch vs auth is refused before identity check/dispatch."""
    out = tmp_path / "out"
    _prepare(out)
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    _write_auth(out, evidence_root)

    # Create auth bound to wrong manifest hash (keep manifest unchanged).
    from cortexroute.research.ids import record_checksum as _rc

    a = json.loads((out / "auth.json").read_text())
    a["manifest_sha256"] = "f" * 64
    a["checksum_sha256"] = "0" * 64
    aobj = ResearchRealExecutionAuthorization.model_validate(a, context={"skip_checksum": True})
    a["checksum_sha256"] = _rc(aobj.model_dump(mode="json"))
    (out / "auth.json").write_text(json.dumps(a), encoding="utf-8")

    calls = {"get": 0, "post": 0}

    class NoContact(_Client):
        def get(self, *a, **k):
            calls["get"] += 1
            return super().get(*a, **k)

        def post(self, *a, **k):
            calls["post"] += 1
            raise AssertionError("no dispatch expected")

    monkeypatch.setattr(httpx, "Client", NoContact)

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = str(out / "manifest.json")
    ex.binding = str(out / "binding.json")
    ex.authorization = str(out / "auth.json")
    ex.dataset_dir = str(out)
    ex.evidence_root = str(evidence_root)
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "test-runner-code"
    ex.runner_config_identity = "test-runner-config"

    with pytest.raises(SystemExit) as exc:
        rv.cmd_execute(ex)
    assert "manifest hash mismatch" in str(exc.value).lower()
    assert calls["get"] == 0
    assert calls["post"] == 0


def test_prepare_preflight_init_no_provider_dispatch(tmp_path: Path, monkeypatch) -> None:
    """Prepare/preflight/init-evidence do not perform provider inference dispatch (no POST)."""
    out = tmp_path / "out"
    calls = {"get": 0, "post": 0}

    class NoContact(_Client):
        def get(self, *a, **k):
            calls["get"] += 1
            return super().get(*a, **k)

        def post(self, *a, **k):
            calls["post"] += 1
            raise AssertionError("no provider dispatch expected")

    monkeypatch.setattr(httpx, "Client", NoContact)

    _prepare(out)
    assert calls["post"] == 0

    # preflight without identity check: no HTTP at all
    pre = type("A", (), {})()
    pre.manifest = str(out / "manifest.json")
    pre.binding = str(out / "binding.json")
    pre.dataset_dir = str(out)
    pre.evidence_root = str((tmp_path / "evidence").resolve())
    (tmp_path / "evidence").mkdir(mode=0o700)
    pre.authorization = None
    pre.model_key = None
    pre.expected_model_digest = None
    rc = rv.cmd_preflight(pre)
    assert rc in (0, 2)  # may report issues; must not dispatch
    assert calls["get"] == 0
    assert calls["post"] == 0

    # init-evidence: no HTTP
    evidence_root = (tmp_path / "evidence2").resolve()
    evidence_root.mkdir(mode=0o700)
    _write_auth(out, evidence_root)
    ini = type("A", (), {})()
    ini.manifest = str(out / "manifest.json")
    ini.binding = str(out / "binding.json")
    ini.authorization = str(out / "auth.json")
    ini.evidence_root = str(evidence_root)
    ini.ledger = str(evidence_root / "ledger.jsonl")
    ini.anchor = str(evidence_root / "ledger.anchor.json")
    assert rv.cmd_init_evidence(ini) == 0
    assert calls["get"] == 0
    assert calls["post"] == 0


def test_execute_refuses_invalid_auth_zero_dispatch(tmp_path: Path, monkeypatch) -> None:
    """Invalid real-auth file is refused before identity check or provider dispatch."""
    from pydantic import ValidationError

    out = tmp_path / "out"
    _prepare(out)
    (out / "auth.json").write_text("{}", encoding="utf-8")
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)

    calls = {"get": 0, "post": 0}

    class NoContact(_Client):
        def get(self, *a, **k):
            calls["get"] += 1
            return super().get(*a, **k)

        def post(self, *a, **k):
            calls["post"] += 1
            raise AssertionError("no dispatch expected")

    monkeypatch.setattr(httpx, "Client", NoContact)

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = str(out / "manifest.json")
    ex.binding = str(out / "binding.json")
    ex.authorization = str(out / "auth.json")
    ex.dataset_dir = str(out)
    ex.evidence_root = str(evidence_root)
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "test-runner-code"
    ex.runner_config_identity = "test-runner-config"
    with pytest.raises((ValidationError, ValueError, SystemExit)):
        rv.cmd_execute(ex)
    assert calls["get"] == 0
    assert calls["post"] == 0
