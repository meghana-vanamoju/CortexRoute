# mypy: ignore-errors
from __future__ import annotations

# import script module
import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.harness.accounting import AccountingPolicyBinding
from cortexroute.research.harness.real_authorization import (
    REAL_OPERATOR_CONFIRMATION_TOKEN,
    RealProviderModelPin,
    ResearchRealExecutionAuthorization,
)

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "research_verification.py"
spec = importlib.util.spec_from_file_location("research_verification", SCRIPT)
rv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rv
spec.loader.exec_module(rv)  # type: ignore[union-attr]


class _Resp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class _Client:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, headers=None):
        assert url == "http://127.0.0.1:11434/api/tags"
        return _Resp(
            200,
            {
                "models": [
                    {
                        "name": "llama3.2:latest",
                        "model": "llama3.2:latest",
                        "digest": (
                            "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
                        ),
                    }
                ]
            },
        )


def test_prepare_creates_verification_scope_and_binds_frozen_reference(tmp_path: Path) -> None:
    out = tmp_path / "out"
    frozen_q = tmp_path / "fq.jsonl"
    frozen_a = tmp_path / "fa.jsonl"
    frozen_q.write_text("{}\n", encoding="utf-8")
    frozen_a.write_text("{}\n", encoding="utf-8")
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
    args.frozen_pilot_queries = str(frozen_q)
    args.frozen_pilot_annotations = str(frozen_a)
    args.frozen_pilot_provenance = None
    args.frozen_pilot_report = None
    args.frozen_pilot_duplicate_reviews = None
    rc = rv.cmd_prepare(args)
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text())
    binding = json.loads((out / "binding.json").read_text())
    assert binding["max_total_requests"] == 1
    plan = json.loads((out / "evidence-plan" / "verification-scope.json").read_text())
    assert manifest["execution_purpose"] == "verification"
    assert manifest["limits"]["max_requests"] == 1
    assert (
        manifest["authorization"]["scope"]
        == "inactive-proposed-verification-scope-no-authorization"
    )
    assert manifest["authorization"]["approval_id"] == "PENDING-OWNER-APPROVAL"
    assert plan["prompt"] == "Reply with the word OK only."
    assert plan["max_requests"] == 1
    assert plan["warmups"] == 0
    assert plan["model_digest"].startswith("sha256:")
    assert plan["frozen_pilot_reference"]["queries_sha256"]
    assert plan["authorization_status"] == "INACTIVE_PROPOSED_SCOPE_NO_OWNER_AUTHORIZATION"
    q = read_jsonl(out / "dataset" / "queries.jsonl")
    assert len(q) == 1 and q[0]["query_text"] == "Reply with the word OK only."


def test_identity_check_rejects_digest_mismatch(monkeypatch: Any) -> None:
    class Bad(_Client):
        def get(self, url, headers=None):
            return _Resp(200, {"models": [{"name": "llama3.2:latest", "digest": "0" * 64}]})

    monkeypatch.setattr(httpx, "Client", Bad)
    try:
        rv._identity_check("ollama/llama3.2:latest", "a" * 64)
    except SystemExit as e:
        assert "digest_mismatch" in str(e)
    else:
        raise AssertionError("expected mismatch")


def test_execute_refuses_without_dispatch_flag(tmp_path: Path) -> None:
    args = type("A", (), {})()
    args.allow_real_dispatch = False
    try:
        rv.cmd_execute(args)
    except SystemExit as e:
        assert "allow-real-dispatch" in str(e)
    else:
        raise AssertionError("expected refusal")


def _make_test_auth(manifest: Any, binding: Any, root: Path) -> ResearchRealExecutionAuthorization:
    pin = RealProviderModelPin(
        provider=ProviderName.OLLAMA,
        model_key="ollama/llama3.2:latest",
        provider_model_id="llama3.2:latest",
        endpoint="http://127.0.0.1:11434",
        model_digest="sha256:a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72",
    )
    return ResearchRealExecutionAuthorization.build(
        approval_id="ra-test-1",
        approved_at_utc=datetime.now(UTC) - timedelta(minutes=1),
        expires_at_utc=datetime.now(UTC) + timedelta(hours=1),
        approver="owner-test",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
        binding_sha256=binding.checksum_sha256,
        query_dataset_sha256=binding.query_dataset_sha256,
        annotation_dataset_sha256=binding.annotation_dataset_sha256,
        validation_report_sha256=binding.validation_report_sha256,
        allowed_provider_model_pairs=(pin,),
        allowed_endpoints=("http://127.0.0.1:11434",),
        endpoint_model_digests={"http://127.0.0.1:11434": pin.model_digest},
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=("q-verification-ok-001",),
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="0.00",
        aggregate_cost_ceiling_usd="0.00",
        financial_bounds_applicable=False,
        resource_policy_ref="rp-v1",
        resource_min_available_ram_bytes=4096 * 1024 * 1024,
        resource_max_swap_growth_bytes=512 * 1024 * 1024,
        resource_local_concurrency=1,
        timeout_seconds=120.0,
        max_context_tokens=2048,
        max_output_tokens=32,
        approved_evidence_root=str(root),
        accounting_policy_sha256="0" * 64,  # placeholder, fixed below
        required_integrity_mode="anchored",
        integrity_trust_acceptance="local-trust-test-only",
        runner_code_identity="test-runner-code",
        runner_config_identity="test-runner-config",
        execution_scope="verification-test-only",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )


def test_prepare_preflight_execute_offline_mocked(tmp_path: Path, monkeypatch: Any) -> None:
    out = tmp_path / "out"
    frozen_q = tmp_path / "fq.jsonl"
    frozen_a = tmp_path / "fa.jsonl"
    frozen_q.write_text("{}\n", encoding="utf-8")
    frozen_a.write_text("{}\n", encoding="utf-8")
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
    args.frozen_pilot_queries = str(frozen_q)
    args.frozen_pilot_annotations = str(frozen_a)
    args.frozen_pilot_provenance = None
    args.frozen_pilot_report = None
    assert rv.cmd_prepare(args) == 0

    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )

    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    evidence_root.chmod(0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    policy = AccountingPolicyBinding.build(
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
        manifest_binding_sha256=binding.checksum_sha256,
        authorization_id=auth.approval_id,
        authorization_sha256=auth.canonical_non_circular_identity_sha256(),
        allowed_provider_model_pairs=("ollama/llama3.2:latest",),
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        max_warmup_requests=0,
        per_request_cost_ceiling_usd="0.000000",
        aggregate_cost_ceiling_usd="0.000000",
        policy_version="stage4b2a-q3-v1",
    )
    auth_payload = auth.model_dump(mode="json")
    auth_payload["accounting_policy_sha256"] = policy.checksum_sha256
    auth_payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.harness.real_authorization import (
        ResearchRealExecutionAuthorization as RAuth,
    )
    from cortexroute.research.ids import record_checksum as _rc

    tmp = RAuth.model_validate(auth_payload, context={"skip_checksum": True})
    auth_payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = RAuth.model_validate(auth_payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")

    monkeypatch.setattr(httpx, "Client", _Client)

    pre = type("A", (), {})()
    pre.manifest = str(out / "manifest.json")
    pre.binding = str(out / "binding.json")
    pre.dataset_dir = str(out)
    pre.evidence_root = str(evidence_root)
    pre.authorization = str(out / "auth.json")
    pre.model_key = "ollama/llama3.2:latest"
    pre.expected_model_digest = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
    assert rv.cmd_preflight(pre) == 0

    # execute: mock transport and runner.run to avoid needing full ledger/anchor setup
    from cortexroute.research.harness.real_runner import RealTransportResponse

    class _FakeTransport:
        def send(self, request: Any) -> RealTransportResponse:
            return RealTransportResponse(
                success=True,
                response_text="OK",
                http_status_code=200,
                usage_prompt=5,
                usage_completion=1,
                provider_reported_cost_usd=None,
                actual_model_id="llama3.2:latest",
                model_digest=None,
                latency_ms=1.0,
            )

    monkeypatch.setattr(rv, "OllamaControlledTransport", lambda: _FakeTransport())
    ran = {}

    class _FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            ran["kwargs"] = kwargs

        def run(self) -> Any:
            return type("S", (), {"ok": True, "observations": [1]})()

    monkeypatch.setattr(rv, "RealEmpiricalRunner", _FakeRunner)

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = pre.manifest
    ex.binding = pre.binding
    ex.authorization = pre.authorization
    ex.dataset_dir = pre.dataset_dir
    ex.evidence_root = pre.evidence_root
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "test-runner-code"
    ex.runner_config_identity = "test-runner-config"
    rc = rv.cmd_execute(ex)
    assert rc == 0
    assert ran["kwargs"]["allow_real_dispatch"] is True
    assert ran["kwargs"]["manifest"].execution_purpose == "verification"


def test_identity_check_accepts_sha256_prefix_and_rejects_missing_model(monkeypatch) -> None:
    monkeypatch.setattr(httpx, "Client", _Client)
    res = rv._identity_check(
        "ollama/llama3.2:latest",
        "sha256:a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72",
    )
    assert res["ok"] is True

    class Missing(_Client):
        def get(self, url, headers=None):
            return _Resp(200, {"models": [{"name": "other:latest", "digest": "0" * 64}]})

    monkeypatch.setattr(httpx, "Client", Missing)
    try:
        rv._identity_check("ollama/llama3.2:latest", "a" * 64)
    except SystemExit as e:
        assert "model_not_installed" in str(e)
    else:
        raise AssertionError("expected missing")


def test_preflight_rejects_expired_real_auth(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    payload = auth.model_dump(mode="json")
    payload["approved_at_utc"] = "2000-01-01T00:00:00+00:00"
    payload["expires_at_utc"] = "2000-01-01T01:00:00+00:00"
    payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = rv.ResearchRealExecutionAuthorization.model_validate(
        payload, context={"skip_checksum": True}
    )
    payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    expired = rv.ResearchRealExecutionAuthorization.model_validate(payload)
    (out / "auth.json").write_text(json.dumps(expired.model_dump(mode="json")), encoding="utf-8")
    pre = type("A", (), {})()
    pre.manifest = str(out / "manifest.json")
    pre.binding = str(out / "binding.json")
    pre.dataset_dir = str(out)
    pre.evidence_root = str(evidence_root)
    pre.authorization = str(out / "auth.json")
    pre.model_key = None
    pre.expected_model_digest = None
    assert rv.cmd_preflight(pre) == 2


def test_execute_refuses_on_manifest_mismatch_and_wrong_prompt(tmp_path: Path, monkeypatch) -> None:
    # prepare
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")

    # wrong prompt
    qpath = out / "dataset" / "queries.jsonl"
    q = json.loads(qpath.read_text().strip())
    q["query_text"] = "WRONG"
    qpath.write_text(json.dumps(q) + "\n", encoding="utf-8")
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
    try:
        rv.cmd_execute(ex)
    except SystemExit as e:
        assert "fixed verification prompt" in str(e)
    else:
        raise AssertionError("expected refusal")


def test_init_evidence_safe_and_refuses_unsafe_reinit(tmp_path: Path) -> None:
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    # compute policy using same method as init_evidence
    policy = rv.AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    auth_payload = auth.model_dump(mode="json")
    auth_payload["accounting_policy_sha256"] = policy.checksum_sha256
    auth_payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = rv.ResearchRealExecutionAuthorization.model_validate(
        auth_payload, context={"skip_checksum": True}
    )
    auth_payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = rv.ResearchRealExecutionAuthorization.model_validate(auth_payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")

    ini = type("A", (), {})()
    ini.manifest = str(out / "manifest.json")
    ini.binding = str(out / "binding.json")
    ini.authorization = str(out / "auth.json")
    ini.evidence_root = str(evidence_root)
    ini.ledger = str(evidence_root / "ledger.jsonl")
    ini.anchor = str(evidence_root / "ledger.anchor.json")
    assert rv.cmd_init_evidence(ini) == 0
    # second init is safe no-op (same policy)
    assert rv.cmd_init_evidence(ini) == 0
    # conflicting state: tamper policy
    pol_path = evidence_root / "ledger.jsonl.policy.json"
    pol = json.loads(pol_path.read_text())
    pol["max_total_requests"] = 2
    pol_path.write_text(json.dumps(pol), encoding="utf-8")
    try:
        rv.cmd_init_evidence(ini)
    except SystemExit as e:
        assert "mismatch" in str(e).lower() or "invalid" in str(e).lower()
    else:
        raise AssertionError("expected refusal")


def test_preflight_fails_on_bad_identity_digest(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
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
    monkeypatch.setattr(httpx, "Client", _Client)
    pre = type("A", (), {})()
    pre.manifest = str(out / "manifest.json")
    pre.binding = str(out / "binding.json")
    pre.dataset_dir = str(out)
    pre.evidence_root = str(tmp_path / "evidence")
    (tmp_path / "evidence").mkdir(mode=0o700)
    pre.authorization = None
    pre.model_key = "ollama/llama3.2:latest"
    pre.expected_model_digest = "0" * 64
    assert rv.cmd_preflight(pre) == 2


def test_execute_refuses_on_runner_identity_mismatch(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    policy = rv.AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    payload = auth.model_dump(mode="json")
    payload["accounting_policy_sha256"] = policy.checksum_sha256
    payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = rv.ResearchRealExecutionAuthorization.model_validate(
        payload, context={"skip_checksum": True}
    )
    payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = rv.ResearchRealExecutionAuthorization.model_validate(payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(httpx, "Client", _Client)

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = str(out / "manifest.json")
    ex.binding = str(out / "binding.json")
    ex.authorization = str(out / "auth.json")
    ex.dataset_dir = str(out)
    ex.evidence_root = str(evidence_root)
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "wrong"
    ex.runner_config_identity = "test-runner-config"
    try:
        rv.cmd_execute(ex)
    except SystemExit as e:
        assert "runner code identity mismatch" in str(e).lower()
    else:
        raise AssertionError("expected")


def test_execute_fails_on_post_dispatch_identity_drift(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    policy = rv.AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    payload = auth.model_dump(mode="json")
    payload["accounting_policy_sha256"] = policy.checksum_sha256
    payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = rv.ResearchRealExecutionAuthorization.model_validate(
        payload, context={"skip_checksum": True}
    )
    payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = rv.ResearchRealExecutionAuthorization.model_validate(payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")

    calls = {"n": 0}

    class DriftClient(_Client):
        def get(self, url, headers=None):
            calls["n"] += 1
            digest = (
                "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
                if calls["n"] == 1
                else "0" * 64
            )
            return _Resp(
                200,
                {
                    "models": [
                        {"name": "llama3.2:latest", "model": "llama3.2:latest", "digest": digest}
                    ]
                },
            )

    monkeypatch.setattr(httpx, "Client", DriftClient)

    from cortexroute.research.harness.real_runner import RealTransportResponse

    class _FakeTransport:
        def send(self, request: Any) -> RealTransportResponse:
            return RealTransportResponse(
                success=True,
                response_text="OK",
                http_status_code=200,
                usage_prompt=5,
                usage_completion=1,
                provider_reported_cost_usd=None,
                actual_model_id="llama3.2:latest",
                model_digest=None,
                latency_ms=1.0,
            )

    monkeypatch.setattr(rv, "OllamaControlledTransport", lambda: _FakeTransport())

    class _FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def run(self) -> Any:
            return type("S", (), {"ok": True, "observations": [1]})()

    monkeypatch.setattr(rv, "RealEmpiricalRunner", _FakeRunner)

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
    rc = rv.cmd_execute(ex)
    assert rc == 2


def test_init_evidence_refuses_partial_existing_state(tmp_path: Path) -> None:
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    policy = rv.AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    auth_payload = auth.model_dump(mode="json")
    auth_payload["accounting_policy_sha256"] = policy.checksum_sha256
    auth_payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = rv.ResearchRealExecutionAuthorization.model_validate(
        auth_payload, context={"skip_checksum": True}
    )
    auth_payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = rv.ResearchRealExecutionAuthorization.model_validate(auth_payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")

    # create partial state (ledger exists but no policy/anchor/integrity)
    (evidence_root / "ledger.jsonl").write_text("", encoding="utf-8")
    ini = type("A", (), {})()
    ini.manifest = str(out / "manifest.json")
    ini.binding = str(out / "binding.json")
    ini.authorization = str(out / "auth.json")
    ini.evidence_root = str(evidence_root)
    ini.ledger = str(evidence_root / "ledger.jsonl")
    ini.anchor = str(evidence_root / "ledger.anchor.json")
    try:
        rv.cmd_init_evidence(ini)
    except SystemExit as e:
        assert "partial" in str(e).lower() or "refusing" in str(e).lower()
    else:
        raise AssertionError("expected refusal")


def test_execute_refuses_on_purpose_mismatch_and_invalid_auth(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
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
    manifest = rv.ExperimentManifest.model_validate(json.loads((out / "manifest.json").read_text()))
    binding = rv.ExperimentInputBinding.model_validate(
        json.loads((out / "binding.json").read_text())
    )
    evidence_root = (tmp_path / "evidence").resolve()
    evidence_root.mkdir(mode=0o700)
    auth = _make_test_auth(manifest, binding, evidence_root)
    policy = rv.AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    payload = auth.model_dump(mode="json")
    payload["accounting_policy_sha256"] = policy.checksum_sha256
    payload["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum as _rc

    tmp = rv.ResearchRealExecutionAuthorization.model_validate(
        payload, context={"skip_checksum": True}
    )
    payload["checksum_sha256"] = _rc(tmp.model_dump(mode="json"))
    auth = rv.ResearchRealExecutionAuthorization.model_validate(payload)
    (out / "auth.json").write_text(json.dumps(auth.model_dump(mode="json")), encoding="utf-8")

    # purpose mismatch: change manifest to empirical
    bad_manifest = json.loads((out / "manifest.json").read_text())
    bad_manifest["execution_purpose"] = "empirical"
    # recompute checksum to make it schema-valid but wrong purpose
    from cortexroute.research.ids import record_checksum as _rc2

    bad_manifest["checksum_sha256"] = "0" * 64
    bad_manifest["checksum_sha256"] = _rc2(
        {k: v for k, v in bad_manifest.items() if k != "checksum_sha256"}
    )
    (out / "bad_manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")

    ex = type("A", (), {})()
    ex.allow_real_dispatch = True
    ex.manifest = str(out / "bad_manifest.json")
    ex.binding = str(out / "binding.json")
    ex.authorization = str(out / "auth.json")
    ex.dataset_dir = str(out)
    ex.evidence_root = str(evidence_root)
    ex.ledger = str(evidence_root / "ledger.jsonl")
    ex.anchor = str(evidence_root / "ledger.anchor.json")
    ex.runner_code_identity = "test-runner-code"
    ex.runner_config_identity = "test-runner-config"
    called = {"n": 0}
    monkeypatch.setattr(
        rv,
        "_identity_check",
        lambda *a, **k: called.__setitem__("n", called["n"] + 1) or {"ok": True},
    )
    try:
        rv.cmd_execute(ex)
    except SystemExit as e:
        assert "verification" in str(e).lower()
    else:
        raise AssertionError("expected refusal")
    assert called["n"] == 0  # blocked before identity/dispatch

    # invalid auth file
    (out / "bad_auth.json").write_text("{}", encoding="utf-8")
    ex.manifest = str(out / "manifest.json")
    ex.authorization = str(out / "bad_auth.json")
    try:
        rv.cmd_execute(ex)
    except (SystemExit, ValueError, TypeError):
        pass
    else:
        raise AssertionError("expected")


def test_prepare_binds_frozen_pilot_duplicate_reviews_when_provided(tmp_path: Path) -> None:
    out = tmp_path / "out"
    frozen_q = tmp_path / "fq.jsonl"
    frozen_a = tmp_path / "fa.jsonl"
    frozen_dr = tmp_path / "dr.json"
    frozen_q.write_text("{}\n", encoding="utf-8")
    frozen_a.write_text("{}\n", encoding="utf-8")
    frozen_dr.write_text('{"reviews":[]}', encoding="utf-8")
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
    args.frozen_pilot_queries = str(frozen_q)
    args.frozen_pilot_annotations = str(frozen_a)
    args.frozen_pilot_provenance = None
    args.frozen_pilot_report = None
    args.frozen_pilot_duplicate_reviews = str(frozen_dr)
    rc = rv.cmd_prepare(args)
    assert rc == 0
    plan = json.loads((out / "evidence-plan" / "verification-scope.json").read_text())
    ref = plan["frozen_pilot_reference"]
    assert ref["duplicate_reviews_path"] == str(frozen_dr)
    assert ref["duplicate_reviews_sha256"]
    binding = json.loads((out / "binding.json").read_text())
    assert "frozen_pilot_duplicate_reviews_sha256" in binding["schema_versions"]


def test_lightweight_models_have_verification_limits() -> None:
    expected = {
        "ollama/qwen2.5:0.5b": (2048, 120.0, 4096, 32),
        "ollama/llama3.2:1b": (2048, 120.0, 4096, 32),
        "ollama/qwen2.5:1.5b": (2048, 180.0, 4096, 32),
    }
    for model_key, limits in expected.items():
        assert model_key in rv.SUPPORTED_MODELS
        assert rv._limits_for_model(model_key) == limits
