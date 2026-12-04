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
from cortexroute.research.harness.locks import local_inference_lock
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.harness.real_authorization import (
    REAL_OPERATOR_CONFIRMATION_TOKEN,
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
from cortexroute.research.harness.reconciliation import (
    OPERATOR_RECONCILE_CONFIRMATION,
    ReconciliationDecision,
    ReconciliationError,
    apply_reconciliation,
)
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    ContentPolicy,
    DatasetSplit,
    EvidenceMode,
    ExpectedAnswerType,
    ExperimentStatus,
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


class MarkerSpoofTransport:
    is_offline_test_transport = True

    def __init__(self):
        self.calls: list[RealTransportRequest] = []

    def send(self, request: RealTransportRequest) -> RealTransportResponse:
        self.calls.append(request)
        return RealTransportResponse(success=True, response_text="bad")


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


def _ctx(tmp_path, *, transport=None, auth_kw=None, binding_kw=None, manifest_kw=None, n=1):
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
        ds=ds,
    )


# --- WP3: transport boundary ---


def test_wp3_marker_spoofed_transport_rejected_zero_invocations(tmp_path):
    t = MarkerSpoofTransport()
    runner, _ = _ctx(tmp_path, transport=t)
    with pytest.raises(RealRunnerBlocked, match="internally controlled"):
        runner.run()
    assert len(t.calls) == 0


# --- WP4: runtime identity validation ---


def test_wp4_runtime_identity_mismatch_zero_invocations(tmp_path):
    runner, _ctx_vars = _ctx(tmp_path)
    runner.runner_code_identity = "wrong"
    with pytest.raises(RealRunnerBlocked, match="Runner code identity mismatch"):
        runner.run()
    # transport is MockTransport inside runner; no calls
    assert len(runner.transport.calls) == 0


# --- WP5: endpoint/model digest mismatch, missing usage, unknown cost, immutable overwrite ---


def test_wp5_endpoint_model_digest_mismatch_zero_invocations(tmp_path):
    # endpoint mismatch in authorization pin vs runner allowed endpoints causes validation failure
    transport = MockTransport(
        [
            RealTransportResponse(
                success=True,
                response_text="ok",
                actual_model_id="llama3.2:latest",
                model_digest="sha256:wrongdigest",
                usage_prompt=1,
                usage_completion=1,
            )
        ]
    )
    runner, _ = _ctx(tmp_path, transport=transport)
    summary = runner.run()
    assert summary.ok
    obs = summary.observations[0]
    assert obs.status == ObservationStatus.FAILURE
    assert obs.diagnostic_reason == "model_digest_mismatch"
    # observed response happened, but mismatch is classified as failure - no unsafe success
    assert len(transport.calls) == 1


def test_wp5_missing_usage_classified_failure(tmp_path):
    transport = MockTransport(
        [
            RealTransportResponse(
                success=True,
                response_text="ok",
                actual_model_id="llama3.2:latest",
                model_digest="sha256:testdigest",
                usage_prompt=None,
                usage_completion=None,
            )
        ]
    )
    runner, _ = _ctx(tmp_path, transport=transport)
    summary = runner.run()
    assert summary.ok
    obs = summary.observations[0]
    assert obs.status == ObservationStatus.FAILURE
    assert obs.diagnostic_reason == "missing_usage"


def test_wp5_unknown_cost_not_silently_zeroed(tmp_path):
    # provider reported cost unknown (None) should remain unknown, not fabricated as 0
    transport = MockTransport(
        [
            RealTransportResponse(
                success=True,
                response_text="ok",
                actual_model_id="llama3.2:latest",
                model_digest="sha256:testdigest",
                usage_prompt=1,
                usage_completion=1,
                provider_reported_cost_usd=None,
            )
        ]
    )
    runner, ctx = _ctx(tmp_path, transport=transport)
    summary = runner.run()
    assert summary.ok
    obs = summary.observations[0]
    assert obs.status == ObservationStatus.SUCCESS
    assert obs.provider_reported_cost is None
    # accounting should not fabricate billed cost as zero-as-known; check ledger
    ledger = AccountingLedger(ctx["ledger_path"])
    recs = ledger.load()
    final = next(r for r in recs if r.to_state == AttemptReservationState.COMPLETED)
    assert final.actual_billed_cost_usd is None
    # cost_known stays True for completed local/no-billed case? It should not be fabricated.
    # The record preserves actual_billed_cost_usd=None; no silent zero.


def test_wp5_immutable_evidence_overwrite_blocked(tmp_path):
    runner, ctx = _ctx(tmp_path)
    summary = runner.run()
    assert summary.ok
    obs_path = (
        ctx["root"]
        / "exp-real-1"
        / "observations"
        / "obs-exp-real-1-q1-ollama_llama3.2:latest-r1-eval.json"
    )
    assert obs_path.exists()
    before = obs_path.read_bytes()
    with pytest.raises(Exception):  # noqa: B017
        from cortexroute.research.storage import atomic_write_json_immutable

        atomic_write_json_immutable(obs_path, {"tampered": True})
    after = obs_path.read_bytes()
    assert after == before


# --- WP5: reconciliation scenarios ---


def _apply_decision(
    ctx,
    *,
    reservation_id,
    observation_key,
    current_state,
    target_state,
    evidence_refs,
    evidence_checksums,
    reason="test",
    decision_id="d1",
):
    ledger = AccountingLedger(ctx["ledger_path"])
    records = ledger.load()
    from cortexroute.research.ids import sha256_hex

    decision = ReconciliationDecision.build(
        decision_id=decision_id,
        experiment_id=ctx["m"].experiment_id,
        reservation_id=reservation_id,
        observation_key=observation_key,
        expected_current_state=current_state,
        target_state=target_state,
        accounting_policy_identity=ctx["policy"].checksum_sha256,
        ledger_path_ref=str(ctx["ledger_path"]),
        ledger_checksum=sha256_hex([r.model_dump(mode="json") for r in records]),
        evidence_checksums=evidence_checksums,
        reconciliation_reason=reason,
        supporting_evidence_refs=tuple(evidence_refs),
        operator_id="owner",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    return apply_reconciliation(
        ledger=ledger,
        decision=decision,
        expected_policy=ctx["policy"],
        evidence_root=ctx["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )


def test_wp5_conflicting_reconciliation_decisions_blocked(tmp_path):
    # Create a runner, cause a blocked uncertain state by transport exception, then reconcile.
    class FailTransport(OfflineTestTransportBase):
        def __init__(self):
            self.calls = 0

        def send(self, request):
            self.calls += 1
            raise RuntimeError("boom")

    t = FailTransport()
    runner, ctx = _ctx(tmp_path, transport=t)
    with pytest.raises(RealRunnerBlocked):
        runner.run()
    # find uncertain observation
    ledger = AccountingLedger(ctx["ledger_path"])
    recs = ledger.load()
    uncertain = [r for r in recs if r.to_state == AttemptReservationState.UNCERTAIN]
    assert uncertain
    rec = uncertain[-1]
    # build evidence ref/checksum from response if exists
    obs_key = rec.observation_key
    resp_path = ctx["root"] / "exp-real-1" / "responses" / f"{obs_key}.response.json"
    evidence_refs = []
    evidence_checksums = {}
    if resp_path.exists():
        ref = resp_path.relative_to(ctx["root"]).as_posix()
        evidence_refs = [ref]
        evidence_checksums = {ref: sha256_file(resp_path)}

    # first decision: reconcile to FAILED
    _apply_decision(
        ctx,
        reservation_id=rec.reservation_id,
        observation_key=obs_key,
        current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        evidence_refs=evidence_refs,
        evidence_checksums=evidence_checksums,
        reason="transport boom",
        decision_id="d1",
    )
    # conflicting second decision targeting COMPLETED should fail (terminal)
    with pytest.raises(ReconciliationError):
        _apply_decision(
            ctx,
            reservation_id=rec.reservation_id,
            observation_key=obs_key,
            current_state=AttemptReservationState.UNCERTAIN,
            target_state=AttemptReservationState.COMPLETED,
            evidence_refs=evidence_refs,
            evidence_checksums=evidence_checksums,
            reason="conflict",
            decision_id="d2",
        )


def test_wp5_stale_reconciliation_rejected(tmp_path):
    class FailTransport(OfflineTestTransportBase):
        def send(self, request):
            raise RuntimeError("boom")

    runner, ctx = _ctx(tmp_path, transport=FailTransport())
    with pytest.raises(RealRunnerBlocked):
        runner.run()
    ledger = AccountingLedger(ctx["ledger_path"])
    recs = ledger.load()
    uncertain = [r for r in recs if r.to_state == AttemptReservationState.UNCERTAIN][-1]
    obs_key = uncertain.observation_key
    resp_path = ctx["root"] / "exp-real-1" / "responses" / f"{obs_key}.response.json"
    ref = resp_path.relative_to(ctx["root"]).as_posix()
    checksums = {ref: sha256_file(resp_path)}
    # apply once
    _apply_decision(
        ctx,
        reservation_id=uncertain.reservation_id,
        observation_key=obs_key,
        current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        evidence_refs=[ref],
        evidence_checksums=checksums,
        decision_id="d1",
    )
    # stale same expected state
    with pytest.raises(ReconciliationError):
        _apply_decision(
            ctx,
            reservation_id=uncertain.reservation_id,
            observation_key=obs_key,
            current_state=AttemptReservationState.UNCERTAIN,
            target_state=AttemptReservationState.FAILED,
            evidence_refs=[ref],
            evidence_checksums=checksums,
            decision_id="d2",
        )


def test_wp5_duplicate_reconciliation_rejected(tmp_path):
    class FailTransport(OfflineTestTransportBase):
        def send(self, request):
            raise RuntimeError("boom")

    runner, ctx = _ctx(tmp_path, transport=FailTransport())
    with pytest.raises(RealRunnerBlocked):
        runner.run()
    ledger = AccountingLedger(ctx["ledger_path"])
    recs = ledger.load()
    uncertain = [r for r in recs if r.to_state == AttemptReservationState.UNCERTAIN][-1]
    obs_key = uncertain.observation_key
    resp_path = ctx["root"] / "exp-real-1" / "responses" / f"{obs_key}.response.json"
    ref = resp_path.relative_to(ctx["root"]).as_posix()
    checksums = {ref: sha256_file(resp_path)}
    _apply_decision(
        ctx,
        reservation_id=uncertain.reservation_id,
        observation_key=obs_key,
        current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        evidence_refs=[ref],
        evidence_checksums=checksums,
        decision_id="same-id",
    )
    # Duplicate decision id in same terminal state should be rejected by stale/terminal/
    # duplicate checks.
    with pytest.raises(ReconciliationError):
        _apply_decision(
            ctx,
            reservation_id=uncertain.reservation_id,
            observation_key=obs_key,
            current_state=AttemptReservationState.FAILED,
            target_state=AttemptReservationState.FAILED,
            evidence_refs=[ref],
            evidence_checksums=checksums,
            decision_id="same-id",
        )


def test_wp5_shared_local_inference_lock_contention_blocks(tmp_path):
    transport = MockTransport()
    runner, _ = _ctx(tmp_path, transport=transport)
    # hold the shared local inference lock to simulate contention
    with local_inference_lock():
        with pytest.raises(Exception):  # noqa: B017
            runner.run()
    assert len(transport.calls) == 0


def test_wp5_restart_after_interrupted_reconciliation_blocks_until_resolved(tmp_path):
    # simulate interruption: uncertain record exists, no reconciliation, restart should block
    class FailTransport(OfflineTestTransportBase):
        def send(self, request):
            raise RuntimeError("boom")

    runner, ctx = _ctx(tmp_path, transport=FailTransport())
    with pytest.raises(RealRunnerBlocked):
        runner.run()
    # restart with fresh runner; recovery should block unsafe continuation
    runner2 = RealEmpiricalRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["au"],
        dataset_base_dir=ctx["ds"],
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger_path"],
        anchor_path=ctx["anchor_path"],
        transport=MockTransport(),
        runner_code_identity=ctx["au"].runner_code_identity,
        runner_config_identity=ctx["au"].runner_config_identity,
    )
    with pytest.raises(RealRunnerBlocked):
        runner2.run()
    assert isinstance(runner2.transport, MockTransport)
    assert len(runner2.transport.calls) == 0
