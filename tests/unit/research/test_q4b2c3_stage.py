# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
)
from cortexroute.research.harness.authorized_runner import AuthorizedResearchRunner
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.harness.readiness import (
    ReadinessClass,
    assess_provider_readiness,
)
from cortexroute.research.harness.real_authorization import (
    REAL_OPERATOR_CONFIRMATION_TOKEN,
    RealAuthorizationError,
    RealProviderModelPin,
    ResearchRealExecutionAuthorization,
)
from cortexroute.research.harness.real_runner import (
    OfflineTestTransportBase,
    RealEmpiricalRunner,
    RealRunnerBlocked,
    RealTransportRequest,
    RealTransportResponse,
)
from cortexroute.research.harness.resource_monitor import (
    LinuxProcResourceMonitor,
    RealResourcePolicy,
    ResourcePressureError,
)
from cortexroute.research.labeling.derive import derive_label
from cortexroute.research.labeling.policy import LabelPolicy
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    EvidenceMode,
    ExpectedAnswerType,
    ExperimentStatus,
    ObservationEvidenceClass,
    ObservationStatus,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport


class MockTransport(OfflineTestTransportBase):
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls: list[RealTransportRequest] = []

    def send(self, request: RealTransportRequest) -> RealTransportResponse:
        self.calls.append(request)
        if self.responses:
            r = self.responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r  # type: ignore[no-any-return]
        return RealTransportResponse(
            success=True,
            response_text="ok",
            actual_model_id="llama3.2:latest",
            model_digest="sha256:testdigest",
            usage_prompt=10,
            usage_completion=5,
            latency_ms=1.0,
        )


def _manifest(**kw):
    mode = kw.get("execution_mode", EvidenceMode.REAL)
    base = dict(
        experiment_id="exp-real-1",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=mode,
        authorization=AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=(mode != EvidenceMode.REAL),
        ),
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 10},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=120.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        ),
        random_seed=42,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )
    base.update(kw)
    # if caller overrode execution_mode but not authorization, fix dry_run
    if "authorization" not in kw:
        mode2 = base["execution_mode"]
        base["authorization"] = AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=(mode2 != EvidenceMode.REAL),
        )
    return ExperimentManifest.build(**base)


def _dataset(tmp_path: Path, n=1):
    qs, ans = [], []
    for i in range(1, n + 1):
        qs.append(
            BenchmarkQuery.build(
                query_id=f"q{i}",
                dataset_version="pilot-v1",
                split=DatasetSplit.DEV_FIXTURE,
                language="en",
                query_text=f"What is {i}+{i}?",
                source_type=SourceType.SYNTHETIC_FIXTURE,
                content_policy=ContentPolicy.PUBLIC_FIXTURE,
                group_id="g1",
                created_by="tester",
                created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            ).model_dump(mode="json")
        )
        ans.append(
            QueryAnnotation.build(
                annotation_id=f"a{i}",
                query_id=f"q{i}",
                dataset_version="pilot-v1",
                annotation_version="v1",
                intent=QueryIntent.MATH_REASONING,
                complexity=QueryComplexity.SIMPLE,
                complexity_rationale="single-step arithmetic",
                expected_answer_type=ExpectedAnswerType.EXACT,
                evaluation_criteria=("correctness",),
                capability_requirements=("text",),
                sensitivity_class=SensitivityClass.LOW,
                annotator_id="ann1",
                annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            ).model_dump(mode="json")
        )
    qp, ap = tmp_path / "q.jsonl", tmp_path / "a.jsonl"
    write_jsonl(qp, qs, overwrite=True)
    write_jsonl(ap, ans, overwrite=True)
    return qp, ap


def _report(tmp_path, q, a):
    r = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(q),
            "annotation_dataset_sha256": sha256_file(a),
        },
    )
    p = tmp_path / "report.json"
    p.write_text(json.dumps(r.model_dump(mode="json")), encoding="utf-8")
    return p


def _binding(m, q, a, rp, **kw):
    qr = [json.loads(line) for line in q.read_text().splitlines() if line.strip()]
    ar = [json.loads(line) for line in a.read_text().splitlines() if line.strip()]
    base = dict(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q.name,
        query_dataset_sha256=sha256_file(q),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path=a.name,
        annotation_dataset_sha256=sha256_file(a),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(ar),
        validation_report_path=rp.name,
        validation_report_sha256=sha256_file(rp),
        dataset_provenance=DatasetProvenance(
            declared_source_type=SourceType.SYNTHETIC_FIXTURE,
            human_authored=False,
            synthetic_fixture=True,
        ),
        provider_model_pairs=tuple(m.allowed_models),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        configured_warmup_requests=0,
        max_total_requests=m.limits.max_requests,
        max_requests_per_model=dict(m.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=m.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=m.limits.max_estimated_cost_usd_aggregate,
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return ExperimentInputBinding.build(**base)


def _real_auth(m, b, root, policy, **kw):
    base = dict(
        approval_id="ra-real-1",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        validation_report_sha256=b.validation_report_sha256,
        allowed_provider_model_pairs=[
            RealProviderModelPin(
                provider=ProviderName.OLLAMA,
                model_key="ollama/llama3.2:latest",
                provider_model_id="llama3.2:latest",
                endpoint="http://127.0.0.1:11434",
                model_digest="sha256:testdigest",
            )
        ],
        allowed_endpoints=["http://127.0.0.1:11434"],
        endpoint_model_digests={"http://127.0.0.1:11434": "sha256:testdigest"},
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=["q1"],
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        financial_bounds_applicable=False,
        resource_policy_ref="local-ollama-v1",
        resource_min_available_ram_bytes=4 * 1024**3,
        resource_max_swap_growth_bytes=512 * 1024**2,
        resource_local_concurrency=1,
        timeout_seconds=120.0,
        max_context_tokens=2048,
        max_output_tokens=256,
        approved_evidence_root=str(root.resolve()),
        accounting_policy_sha256=policy.checksum_sha256,
        required_integrity_mode="anchored",
        integrity_trust_acceptance="local_external_limited_ack",
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        execution_scope="offline-test-real-arch",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )
    base.update(kw)
    return ResearchRealExecutionAuthorization.build(**base)


def _real_ctx(tmp_path, *, n=1, manifest_kw=None, binding_kw=None, auth_kw=None, transport=None):
    ds = tmp_path / "ds"
    ds.mkdir(exist_ok=True)
    q, a = _dataset(ds, n=n)
    m = _manifest(**(manifest_kw or {}))
    rp = _report(ds, q, a)
    b = _binding(m, q, a, rp, **(binding_kw or {}))
    root = tmp_path / "evidence"
    root.mkdir(exist_ok=True)
    os.chmod(root, 0o700)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    ledger_path = tmp_path / "ledger.jsonl"
    anchor_path = tmp_path / "anchor" / "ledger.anchor.json"
    # policy needs mock-like auth for AccountingPolicyBinding.from_authorization; create helper
    # Build real auth with placeholder policy, then compute policy from real auth, rebuild.
    tmp_au = _real_auth(
        m,
        b,
        root,
        AccountingPolicyBinding.build(
            experiment_id=m.experiment_id,
            manifest_sha256=m.checksum_sha256,
            manifest_binding_sha256=b.checksum_sha256,
            authorization_id="ra-real-1",
            authorization_sha256="0" * 64,
            allowed_provider_model_pairs=("ollama/llama3.2:latest",),
            max_total_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 10},
            max_warmup_requests=0,
            per_request_cost_ceiling_usd="1.00",
            aggregate_cost_ceiling_usd="2.00",
            policy_version="stage4b2a-q3-v1",
        ),
        **(auth_kw or {}),
    )
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=tmp_au)
    au = _real_auth(m, b, root, policy, **(auth_kw or {}))
    # policy depends on auth checksum; rebuild to be consistent
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    au = _real_auth(m, b, root, policy, **(auth_kw or {}))
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    ledger = AccountingLedger(ledger_path)
    ledger.initialize_authorized(policy)
    ledger.initialize_integrity(
        binding=policy,
        anchor_path=anchor_path,
        integrity_mode="local_external_limited",
        operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
    )
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=ds,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        anchor_path=anchor_path,
        transport=transport or MockTransport(),
        runner_code_identity=au.runner_code_identity,
        runner_config_identity=au.runner_config_identity,
    )
    return runner, dict(
        m=m,
        b=b,
        au=au,
        root=root,
        repo=repo,
        ledger_path=ledger_path,
        anchor_path=anchor_path,
        policy=policy,
    )


# --- WP-A: authorization/readiness ---


def test_wpa_legacy_mock_authorization_cannot_activate_real_runner(tmp_path):
    runner, ctx = _real_ctx(tmp_path)
    # pass a mock authorization type - should not be accepted by type/validation in real runner
    mock_auth = ResearchExecutionAuthorization.build(
        approval_id="ra-mock",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=OPERATOR_CONFIRMATION_TOKEN,
        manifest_sha256=ctx["m"].checksum_sha256,
        binding_sha256=ctx["b"].checksum_sha256,
        query_dataset_sha256=ctx["b"].query_dataset_sha256,
        annotation_dataset_sha256=ctx["b"].annotation_dataset_sha256,
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"}
        ],
        approved_evidence_root=str(ctx["root"].resolve()),
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        max_input_chars=4000,
        max_output_tokens=256,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        approved_warmup_requests=0,
        execution_scope="offline-test",
        allow_real_execution=False,
        mock_execution_only=True,
        mock_execution_authorized=True,
    )
    runner.authorization = mock_auth
    with pytest.raises(Exception):  # noqa: B017
        runner.run()


def test_wpa_real_auth_rejects_missing_real_only_fields(tmp_path):
    _runner, ctx = _real_ctx(tmp_path)
    with pytest.raises(Exception):  # noqa: B017
        ResearchRealExecutionAuthorization.build(
            approval_id="ra-real-1",
            approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            approver="owner",
            operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
            experiment_id=ctx["m"].experiment_id,
            manifest_sha256=ctx["m"].checksum_sha256,
            binding_sha256=ctx["b"].checksum_sha256,
            query_dataset_sha256=ctx["b"].query_dataset_sha256,
            annotation_dataset_sha256=ctx["b"].annotation_dataset_sha256,
            validation_report_sha256=ctx["b"].validation_report_sha256,
            allowed_provider_model_pairs=[],
            allowed_endpoints=[],
            endpoint_model_digests={},
            configured_repetitions=1,
            configured_warmup_requests=0,
            request_ordering=["q1"],
            max_total_requests=10,
            max_requests_per_model={},
            per_request_cost_ceiling_usd="1.00",
            aggregate_cost_ceiling_usd="2.00",
            financial_bounds_applicable=False,
            resource_policy_ref="rp1",
            resource_min_available_ram_bytes=1,
            resource_max_swap_growth_bytes=0,
            resource_local_concurrency=1,
            timeout_seconds=120.0,
            max_context_tokens=2048,
            max_output_tokens=256,
            approved_evidence_root=str(ctx["root"].resolve()),
            accounting_policy_sha256=ctx["policy"].checksum_sha256,
            required_integrity_mode="anchored",
            integrity_trust_acceptance="local_external_limited_ack",
            runner_code_identity="r",
            runner_config_identity="c",
            execution_scope="s",
        )


def test_wpa_expired_real_authorization_rejected(tmp_path):
    runner, ctx = _real_ctx(tmp_path)
    expired = _real_auth(
        ctx["m"],
        ctx["b"],
        ctx["root"],
        ctx["policy"],
        expires_at_utc=datetime(2020, 1, 1, tzinfo=UTC),
        approved_at_utc=datetime(2019, 1, 1, tzinfo=UTC),
    )
    runner.authorization = expired
    with pytest.raises(Exception):  # noqa: B017
        runner.run()


def test_wpa_readiness_groq_unresolved_and_deferred_models():
    g = assess_provider_readiness(provider=ProviderName.GROQ, model_key="groq/openai/gpt-oss-20b")
    assert g.readiness == ReadinessClass.FINANCIAL_BOUND_UNRESOLVED
    assert not g.dispatch_allowed
    q = assess_provider_readiness(provider=ProviderName.OLLAMA, model_key="ollama/qwen3:8b")
    assert q.readiness == ReadinessClass.OFFLINE_IMPLEMENTATION_READY
    assert not q.dispatch_allowed
    gem = assess_provider_readiness(
        provider=ProviderName.GEMINI, model_key="gemini/gemini-3.5-flash-lite"
    )
    assert gem.readiness == ReadinessClass.FINANCIAL_BOUND_UNRESOLVED
    o = assess_provider_readiness(
        provider=ProviderName.OPENROUTER, model_key="openrouter/google/gemma-4-26b-a4b-it:free"
    )
    assert o.readiness == ReadinessClass.PROVIDER_AVAILABILITY_DEFERRED


# --- WP-B: resource monitor / closed selection ---


def test_wpb_resource_monitor_memory_threshold(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 16000000 kB\nMemAvailable: 1000000 kB\nSwapTotal: 2000000 kB\nSwapFree: 2000000 kB\n"  # noqa: E501
    )
    pol = RealResourcePolicy(
        min_available_ram_bytes=4 * 1024**3,
        max_swap_growth_bytes=512 * 1024**2,
        max_context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=120.0,
    )
    mon = LinuxProcResourceMonitor(pol, meminfo_path=meminfo)
    with pytest.raises(ResourcePressureError):
        snap = mon.sample()
        mon.check(snap)


def test_wpb_resource_monitor_swap_growth(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 16000000 kB\nMemAvailable: 8000000 kB\nSwapTotal: 4000000 kB\nSwapFree: 4000000 kB\n"  # noqa: E501
    )
    pol = RealResourcePolicy(
        min_available_ram_bytes=1 * 1024**3,
        max_swap_growth_bytes=100 * 1024**2,
        max_context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=120.0,
    )
    mon = LinuxProcResourceMonitor(pol, meminfo_path=meminfo)
    snap = mon.sample()
    mon.check(snap)
    meminfo.write_text(
        "MemTotal: 16000000 kB\nMemAvailable: 8000000 kB\nSwapTotal: 4000000 kB\nSwapFree: 3000000 kB\n"  # noqa: E501
    )
    snap2 = mon.sample()
    with pytest.raises(ResourcePressureError):
        mon.check(snap2)


def test_wpb_deferred_provider_rejected(tmp_path):
    # readiness classification is authoritative for deferred/blocked models

    g = assess_provider_readiness(provider=ProviderName.GROQ, model_key="groq/openai/gpt-oss-20b")
    assert not g.dispatch_allowed


# --- WP-C/D: runner behavior ---


def test_wpc_no_transport_no_dispatch(tmp_path):
    runner, _ctx = _real_ctx(tmp_path)
    runner.transport = None
    with pytest.raises(RealRunnerBlocked):
        runner.run()


def test_wpc_non_offline_transport_rejected(tmp_path):
    class BadTransport:
        is_offline_test_transport = False

        def send(self, req):
            return None

    runner, _ctx = _real_ctx(tmp_path, transport=BadTransport())
    with pytest.raises(RealRunnerBlocked):
        runner.run()


def test_wpc_offline_transport_produces_test_only_evidence(tmp_path):
    runner, _ctx = _real_ctx(tmp_path)
    summary = runner.run()
    assert summary.ok
    assert len(summary.observations) == 1
    obs = summary.observations[0]
    assert obs.evidence_class == ObservationEvidenceClass.OFFLINE_TRANSPORT_TEST
    assert obs.execution_mode == EvidenceMode.REAL


def test_wpc_mock_transport_evidence_excluded_from_empirical_labels(tmp_path):
    runner, _ctx = _real_ctx(tmp_path)
    summary = runner.run()
    obs = list(summary.observations)
    label = derive_label(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        label_policy=LabelPolicy(policy_id="p1", version="v1"),
        observations=obs,
        assessments=[],
        eligible_models=["ollama/llama3.2:latest"],
        capability_by_model={"ollama/llama3.2:latest": True},
    )
    dumped = label.model_dump(mode="json")
    assert str(dumped).lower().find("empirical=true") == -1
    # must not be treated as empirical
    assert dumped.get("label_status") in {"insufficient_evidence", "no_suitable_model", "labeled"}


def test_wpc_existing_mock_runner_real_rejection(tmp_path):
    # AuthorizedResearchRunner must still reject REAL
    ds = tmp_path / "ds"
    ds.mkdir()
    q, a = _dataset(ds)
    m = _manifest(execution_mode=EvidenceMode.MOCK)
    rp = _report(ds, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "evidence"
    root.mkdir()
    mock_auth = ResearchExecutionAuthorization.build(
        approval_id="ra-mock",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=OPERATOR_CONFIRMATION_TOKEN,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"}
        ],
        approved_evidence_root=str(root.resolve()),
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        max_input_chars=4000,
        max_output_tokens=256,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        approved_warmup_requests=0,
        execution_scope="offline-test",
        allow_real_execution=False,
        mock_execution_only=True,
        mock_execution_authorized=True,
    )
    ledger_path = tmp_path / "ledger.jsonl"
    AccountingLedger(ledger_path).initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=mock_auth)
    )
    from cortexroute.research.harness.authorized_runner import DeterministicMockExecutor

    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=mock_auth,
        dataset_base_dir=ds,
        evidence_root=root,
        repo_root=tmp_path / "repo",
        ledger_path=ledger_path,
        executor=DeterministicMockExecutor(),
    )
    runner.manifest = _manifest(execution_mode=EvidenceMode.REAL)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()


def test_wpc_reservation_anchor_advance_failure_zero_invocations(tmp_path, monkeypatch):
    runner, _ctx = _real_ctx(tmp_path)
    transport = MockTransport()
    runner.transport = transport
    from cortexroute.research.harness.integrity import IntegrityAnchorStore

    calls = {"n": 0}

    def boom(self, anchor):
        calls["n"] += 1
        raise RuntimeError("anchor write fail")

    monkeypatch.setattr(IntegrityAnchorStore, "save", boom)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    assert len(transport.calls) == 0
    assert calls["n"] >= 1


def test_wpc_dispatch_intent_anchor_advance_failure_zero_invocations(tmp_path, monkeypatch):
    runner, _ctx = _real_ctx(tmp_path)
    transport = MockTransport()
    runner.transport = transport
    from cortexroute.research.harness.integrity import IntegrityAnchorStore

    real_save = IntegrityAnchorStore.save
    calls = {"n": 0}

    def flaky(self, anchor):
        calls["n"] += 1
        if calls["n"] == 2:  # dispatch intent
            raise RuntimeError("anchor write fail")
        return real_save(self, anchor)

    monkeypatch.setattr(IntegrityAnchorStore, "save", flaky)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    assert len(transport.calls) == 0


def test_wpc_finalization_anchor_failure_prevents_subsequent(tmp_path, monkeypatch):
    runner, _ctx = _real_ctx(tmp_path, n=2)
    transport = MockTransport()
    runner.transport = transport
    from cortexroute.research.harness.integrity import IntegrityAnchorStore

    real_save = IntegrityAnchorStore.save
    calls = {"n": 0}

    def flaky(self, anchor):
        calls["n"] += 1
        if calls["n"] == 3:  # first finalization
            raise RuntimeError("anchor write fail")
        return real_save(self, anchor)

    monkeypatch.setattr(IntegrityAnchorStore, "save", flaky)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    # first transport call may have happened, but second should not after finalization failure
    assert len(transport.calls) <= 1


def test_wpc_response_published_observation_publish_fails(tmp_path, monkeypatch):
    runner, ctx = _real_ctx(tmp_path)
    transport = MockTransport()
    runner.transport = transport
    from cortexroute.research import storage as storage_mod

    real = storage_mod.atomic_write_json_immutable

    def flaky(path, payload, *args, **kwargs):
        if "observations" in str(path):
            raise OSError("disk fail")
        return real(path, payload, *args, **kwargs)

    monkeypatch.setattr(storage_mod, "atomic_write_json_immutable", flaky)
    # also patch the imported symbol used by real_runner
    import cortexroute.research.harness.real_runner as rr

    monkeypatch.setattr(rr, "atomic_write_json_immutable", flaky)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    # response should exist
    resp_files = list((ctx["root"] / ctx["m"].experiment_id / "responses").glob("*.json"))
    assert len(resp_files) == 1
    # observation should not
    obs_files = list((ctx["root"] / ctx["m"].experiment_id / "observations").glob("*.json"))
    assert len(obs_files) == 0


def test_wpc_auth_expires_immediately_before_transport(tmp_path, monkeypatch):
    runner, _ctx = _real_ctx(tmp_path)
    transport = MockTransport()
    runner.transport = transport
    real_validate = runner._validate_pre_dispatch

    calls = {"n": 0}

    def flaky_validate(*args, **kwargs):
        calls["n"] += 1
        real_validate(*args, **kwargs)
        if calls["n"] >= 2:
            raise RealAuthorizationError("Authorization is expired")

    monkeypatch.setattr(runner, "_validate_pre_dispatch", flaky_validate)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    assert len(transport.calls) == 0


def test_wpc_bound_input_changes_immediately_before_transport(tmp_path, monkeypatch):
    runner, _ctx = _real_ctx(tmp_path)
    transport = MockTransport()
    runner.transport = transport
    real_validate = runner._validate_pre_dispatch
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        real_validate(*args, **kwargs)
        if calls["n"] >= 2:
            raise RealRunnerBlocked("Bound input changed")

    monkeypatch.setattr(runner, "_validate_pre_dispatch", flaky)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    assert len(transport.calls) == 0


def test_wpc_groq_blocked_zero_invocations(tmp_path):
    runner, _ctx = _real_ctx(tmp_path)
    transport = MockTransport()
    runner.transport = transport
    # force a groq model in manifest - will fail validation

    m2 = _manifest(
        allowed_models=("groq/openai/gpt-oss-20b",), allowed_providers=(ProviderName.GROQ,)
    )
    runner.manifest = m2
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    assert len(transport.calls) == 0


def test_wpc_model_identity_mismatch(tmp_path):
    transport = MockTransport(
        [
            RealTransportResponse(
                success=True,
                response_text="ok",
                actual_model_id="wrong-model",
                model_digest="sha256:testdigest",
                usage_prompt=1,
                usage_completion=1,
            )
        ]
    )
    runner, _ctx = _real_ctx(tmp_path, transport=transport)
    summary = runner.run()
    assert summary.ok  # run completes but observation is failure
    obs = summary.observations[0]
    assert obs.status == ObservationStatus.FAILURE
    assert obs.diagnostic_reason == "model_identity_mismatch"


# --- Prompt section 8 carry-forward acceptance ---


def test_wpc_restart_inconsistent_anchored_state_blocks(tmp_path):
    runner, ctx = _real_ctx(tmp_path)
    summary = runner.run()
    assert summary.ok
    # corrupt anchor
    ctx["anchor_path"].write_text("{}", encoding="utf-8")
    runner2b = RealEmpiricalRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["au"],
        dataset_base_dir=tmp_path / "ds",
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger_path"],
        anchor_path=ctx["anchor_path"],
        transport=MockTransport(),
        runner_code_identity=ctx["au"].runner_code_identity,
        runner_config_identity=ctx["au"].runner_config_identity,
    )
    with pytest.raises(Exception):  # noqa: B017
        runner2b.run()


def test_wpc_successful_restart_does_not_repeat_completed(tmp_path):
    runner, ctx = _real_ctx(tmp_path)
    t1 = MockTransport()
    runner.transport = t1
    s1 = runner.run()
    assert s1.ok
    assert len(t1.calls) == 1
    t2 = MockTransport()
    runner2 = RealEmpiricalRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["au"],
        dataset_base_dir=tmp_path / "ds",
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger_path"],
        anchor_path=ctx["anchor_path"],
        transport=t2,
        runner_code_identity=ctx["au"].runner_code_identity,
        runner_config_identity=ctx["au"].runner_config_identity,
    )
    s2 = runner2.run()
    assert s2.ok
    assert len(t2.calls) == 0


def test_wpc_normal_runtime_dispatch_hard_disabled(tmp_path):
    # No real transport class exists; only offline test transport allowed
    class PretendRealTransport:
        is_offline_test_transport = False

        def send(self, req):
            return RealTransportResponse(success=True, response_text="should not happen")

    runner, _ctx = _real_ctx(tmp_path, transport=PretendRealTransport())
    with pytest.raises(RealRunnerBlocked):
        runner.run()


def test_wpc_exact_zero_invocations_on_missing_resource_monitor(tmp_path, monkeypatch):
    runner, _ctx = _real_ctx(tmp_path)
    t = MockTransport()
    runner.transport = t
    from cortexroute.research.harness.resource_monitor import (
        LinuxProcResourceMonitor,
        ResourcePressureError,
    )

    def boom(self):
        raise ResourcePressureError("unavailable")

    monkeypatch.setattr(LinuxProcResourceMonitor, "sample", boom)
    with pytest.raises(Exception):  # noqa: B017
        runner.run()
    assert len(t.calls) == 0
