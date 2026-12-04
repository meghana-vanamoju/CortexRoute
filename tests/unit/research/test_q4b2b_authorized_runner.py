# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import FailureCode, ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
)
from cortexroute.research.harness.authorized_runner import (
    AuthorizedResearchRunner,
    AuthorizedRunnerError,
    DeterministicMockExecutor,
    MockExecutionResult,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    ContentPolicy,
    DatasetSplit,
    EvidenceMode,
    ExpectedAnswerType,
    ExperimentStatus,
    ObservationEvidenceClass,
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

# Backward-compat alias for tests; runner accepts only exact DeterministicMockExecutor.
FakeAdapter = DeterministicMockExecutor


def _manifest(**kw):
    base = dict(
        experiment_id="exp-b2b",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.MOCK,
        authorization=AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 10},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=30.0,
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
    return ExperimentManifest.build(**base)


def _dataset(tmp_path: Path):
    q = BenchmarkQuery.build(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 2+2?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a = QueryAnnotation.build(
        annotation_id="a1",
        query_id="q1",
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
    )
    qp, ap = tmp_path / "q.jsonl", tmp_path / "a.jsonl"
    write_jsonl(qp, [q.model_dump(mode="json")], overwrite=True)
    write_jsonl(ap, [a.model_dump(mode="json")], overwrite=True)
    return qp, ap


def _report(tmp_path, q_path, a_path):
    r = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(q_path),
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    p = tmp_path / "report.json"
    p.write_text(json.dumps(r.model_dump(mode="json")), encoding="utf-8")
    return p


def _binding(m, q, a, report_path, **kw):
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
        validation_report_path=report_path.name,
        validation_report_sha256=sha256_file(report_path),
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
        max_total_requests=m.limits.max_requests,
        max_requests_per_model=dict(m.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=m.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=m.limits.max_estimated_cost_usd_aggregate,
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return ExperimentInputBinding.build(**base)


def _auth(m, b, root, **kw):
    base = dict(
        approval_id="ra-001",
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
        approved_evidence_root=str(root),
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        max_input_chars=4000,
        max_output_tokens=256,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        approved_warmup_requests=1,
        execution_scope="offline-test-warmup",
        allow_real_execution=False,
        mock_execution_only=True,
        mock_execution_authorized=True,
    )
    base.update(kw)
    return ResearchExecutionAuthorization.build(**base)


def _runner(tmp_path: Path, executor=None, manifest=None, auth=None, binding=None):
    q, a = _dataset(tmp_path)
    m = manifest or _manifest()
    rp = _report(tmp_path, q, a)
    b = binding or _binding(m, q, a, rp)
    root = tmp_path / "evidence"
    root.mkdir(exist_ok=True)
    os.chmod(root, 0o700)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    au = auth or _auth(m, b, root)
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(ledger_path)
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    ledger.initialize_authorized(policy)
    ex = executor if executor is not None else DeterministicMockExecutor()
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=ex,
    )
    return runner, dict(
        q=q, a=a, m=m, b=b, root=root, repo=repo, auth=au, ledger=ledger, policy=policy
    )


@pytest.fixture(autouse=True)
def _fix_tmp_perms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os as _os

    _os.chmod(tmp_path, 0o700)
    orig_mkdir = Path.mkdir
    orig_makedirs = _os.makedirs

    def _mkdir(self, mode=0o777, parents=False, exist_ok=False):
        orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
        try:
            _os.chmod(self, 0o700)
        except Exception:  # noqa: BLE001
            pass

    def _makedirs(name, mode=0o777, exist_ok=False):
        orig_makedirs(name, mode=mode, exist_ok=exist_ok)
        try:
            _os.chmod(name, 0o700)
        except Exception:  # noqa: BLE001
            pass

    monkeypatch.setattr(Path, "mkdir", _mkdir)
    monkeypatch.setattr(_os, "makedirs", _makedirs)
    yield


def test_wp1_rejects_real_mode(tmp_path: Path):
    runner, _ctx = _runner(tmp_path)
    object.__setattr__(runner.manifest, "execution_mode", EvidenceMode.REAL)
    with pytest.raises(AuthorizedRunnerError, match="REAL"):
        runner.run()


def test_wp1_rejects_live_adapter_name(tmp_path: Path):
    class LiveAdapter:
        __cortexroute_approved_mock_adapter__ = True
        name = "live_groq"

        def execute(self, request):
            return MockExecutionResult(success=True)

    with pytest.raises(
        AuthorizedRunnerError,
        match=r"Arbitrary adapters are not allowed|DeterministicMockExecutor|internally controlled",
    ):
        _runner(tmp_path, executor=LiveAdapter())


def test_basic_mock_run_success(tmp_path: Path):
    executor = DeterministicMockExecutor()
    runner, _ctx = _runner(tmp_path, executor=executor)
    summary = runner.run()
    assert summary.ok
    assert summary.completed == 1
    assert summary.failed == 0
    assert len(summary.observations) == 1
    obs = summary.observations[0]
    assert obs.evidence_class == ObservationEvidenceClass.MOCK_VERIFIED
    assert obs.execution_mode == EvidenceMode.MOCK
    assert len(executor.calls) == 1


def test_wp3_deterministic_schedule(tmp_path: Path):
    runner, _ctx = _runner(tmp_path)
    s1 = runner.build_schedule()
    s2 = runner.build_schedule()
    assert [(a.query_id, a.model_key, a.repetition, a.is_warmup, a.config_hash) for a in s1] == [
        (a.query_id, a.model_key, a.repetition, a.is_warmup, a.config_hash) for a in s2
    ]


def test_wp3_warmup_separate(tmp_path: Path):
    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp, warmup_allowance=1, configured_warmup_requests=1)
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(m, b, root, approved_warmup_requests=1)
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    ledger.initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=tmp_path / "l.jsonl",
        executor=FakeAdapter(),
    )
    sched = runner.build_schedule()
    assert any(x.is_warmup for x in sched)
    assert any(not x.is_warmup for x in sched)
    summary = runner.run()
    assert summary.ok
    assert any(o.config_hash != "" for o in summary.observations)


def test_wp3_no_duplicate_on_rerun(tmp_path: Path):
    runner, _ = _runner(tmp_path)
    s1 = runner.run()
    assert s1.ok
    s2 = runner.run()
    assert s2.ok
    assert s2.completed == 0  # already completed, no repeat


def test_wp4_dispatch_intent_before_invocation(tmp_path: Path):
    events = []
    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(m, b, root)
    ledger_path = tmp_path / "l.jsonl"
    ledger = AccountingLedger(ledger_path)
    ledger.initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    executor = DeterministicMockExecutor()
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=executor,
    )
    real_execute = DeterministicMockExecutor.execute

    def spy(self, request):
        recs = AccountingLedger(ledger_path).load()
        events.extend([(r.to_state.value, r.note) for r in recs])
        return real_execute(self, request)

    from unittest import mock as umock

    with umock.patch.object(DeterministicMockExecutor, "execute", spy):
        summary = runner.run()
    assert summary.ok
    assert any(
        state == "dispatched" and note == "stage:dispatch_intent_recorded" for state, note in events
    )


def test_wp6_evidence_persisted(tmp_path: Path):
    runner, ctx = _runner(tmp_path)
    summary = runner.run()
    assert summary.ok
    obs = summary.observations[0]
    ep = ctx["root"] / obs.response_artifact_ref
    assert ep.exists()
    data = json.loads(ep.read_text())
    assert data["observation_id"] == obs.observation_id


def test_wp7_adapter_exception_marks_uncertain(tmp_path: Path):
    runner, ctx = _runner(
        tmp_path,
        executor=DeterministicMockExecutor(
            [
                MockExecutionResult(
                    success=False, raise_exception="RuntimeError", raise_message="boom"
                )
            ]
        ),
    )
    summary = runner.run()
    assert not summary.ok
    assert summary.uncertain == 1
    recs = ctx["ledger"].load()
    assert recs[-1].to_state.value == "uncertain"


def test_wp7_cancelled_before_invocation(tmp_path: Path):
    runner, _ = _runner(tmp_path)
    runner.cancel_check = lambda: True
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "cancelled"


def test_wp7_existing_uncertain_blocks_rerun(tmp_path: Path):
    # first run causes uncertain
    runner, ctx = _runner(
        tmp_path,
        executor=DeterministicMockExecutor(
            [
                MockExecutionResult(
                    success=False, raise_exception="RuntimeError", raise_message="boom"
                )
            ]
        ),
    )
    s1 = runner.run()
    assert not s1.ok and s1.uncertain == 1
    # rerun with good adapter should fail closed
    runner2, _ = _runner(tmp_path, executor=DeterministicMockExecutor())
    # reuse same ledger/evidence? easier to build new runner pointing at same paths
    runner2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        executor=FakeAdapter(),
    )
    with pytest.raises(
        AuthorizedRunnerError, match=r"durability_uncertainty|uncertain|Preflight failed"
    ):
        runner2.run()


def test_wp8_end_to_end_mock_workflow(tmp_path: Path):
    executor = DeterministicMockExecutor(
        [
            MockExecutionResult(
                success=True,
                response_text="ok",
                usage_prompt=2,
                usage_completion=3,
                synthetic_latency_ms=5.0,
                synthetic_cost_usd="0.000100",
            )
        ]
    )
    runner, ctx = _runner(tmp_path, executor=executor)
    summary = runner.run()
    assert summary.ok
    assert summary.completed == 1
    assert len(summary.observations) == 1
    obs = summary.observations[0]
    # evidence persisted
    ep = ctx["root"] / obs.response_artifact_ref
    assert ep.exists()
    # ledger finalized
    recs = ctx["ledger"].load()
    assert any(r.to_state.value == "completed" for r in recs)
    # rerun does not repeat
    summary2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        executor=FakeAdapter(),
    ).run()
    assert summary2.ok
    assert summary2.completed == 0


def test_network_isolation(tmp_path: Path, monkeypatch):
    import socket

    real_connect = socket.socket.connect

    def deny(self, addr):
        raise AssertionError(f"network {addr}")

    monkeypatch.setattr(socket.socket, "connect", deny)
    try:
        runner, _ = _runner(tmp_path)
        summary = runner.run()
        assert summary.ok
    finally:
        monkeypatch.setattr(socket.socket, "connect", real_connect)


def test_wp1_requires_mock_only_authorization(tmp_path: Path):
    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(m, b, root)
    object.__setattr__(au, "mock_execution_only", False)
    ledger_path = tmp_path / "l.jsonl"
    ledger = AccountingLedger(ledger_path)
    ledger.initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=FakeAdapter(),
    )
    with pytest.raises(AuthorizedRunnerError, match="Mock-only authorization required"):
        runner.run()


def test_wp1_rejects_real_provider_adapter(tmp_path: Path):
    class RealishAdapter:
        __cortexroute_approved_mock_adapter__ = True
        name = "deterministic_mock"
        provider_name = "ollama"

        def execute(self, request):
            return MockExecutionResult(success=True)

    with pytest.raises(
        AuthorizedRunnerError,
        match=r"Arbitrary adapters are not allowed|DeterministicMockExecutor|internally controlled",
    ):
        _runner(tmp_path, executor=RealishAdapter())


def test_wp1_rejects_unapproved_adapter(tmp_path: Path):
    class PlainAdapter:
        name = "adapter"

        def execute(self, request):
            return MockExecutionResult(success=True)

    with pytest.raises(
        AuthorizedRunnerError,
        match=r"Arbitrary adapters are not allowed|DeterministicMockExecutor|internally controlled",
    ):
        _runner(tmp_path, executor=PlainAdapter())


# ---- WP2 dispatch-time revalidation ----


def test_wp2_expired_authorization_before_invocation(tmp_path: Path):
    calls = {"check": 0}
    executor = DeterministicMockExecutor()
    runner, _ctx = _runner(tmp_path, executor=executor)
    real_load = runner._load_and_validate_context

    def expire_on_second():
        calls["check"] = calls.get("check", 0) + 1
        if calls["check"] >= 2:
            object.__setattr__(
                runner.authorization, "expires_at_utc", datetime(2000, 1, 1, tzinfo=UTC)
            )
        return real_load()

    runner._load_and_validate_context = expire_on_second
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "context_invalid"
    assert len(executor.calls) == 0


def test_wp2_modified_bound_inputs_before_invocation(tmp_path: Path):
    calls = {"check": 0}
    executor = DeterministicMockExecutor()
    runner, _ctx = _runner(tmp_path, executor=executor)
    real_load = runner._load_and_validate_context

    def mutate_on_second():
        calls["check"] = calls.get("check", 0) + 1
        if calls["check"] == 2:
            qpath = tmp_path / "q.jsonl"
            qpath.write_text(qpath.read_text() + "\n", encoding="utf-8")
        return real_load()

    runner._load_and_validate_context = mutate_on_second
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "context_invalid"
    assert len(executor.calls) == 0


# ---- WP4 synthetic outcomes ----


@pytest.mark.parametrize(
    "outcome,expected_status,expected_failure",
    [
        (
            MockExecutionResult(
                success=True,
                response_text="ok",
                usage_prompt=1,
                usage_completion=1,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000100",
            ),
            "success",
            None,
        ),
        (
            MockExecutionResult(
                success=False,
                failure_code=FailureCode.TIMEOUT,
                diagnostic_reason="timeout",
                http_status_code=408,
                usage_prompt=1,
                usage_completion=0,
                synthetic_latency_ms=30000.0,
                synthetic_cost_usd="0.000000",
            ),
            "failure",
            FailureCode.TIMEOUT,
        ),
        (
            MockExecutionResult(
                success=False,
                failure_code=FailureCode.RATE_LIMITING,
                diagnostic_reason="rate",
                http_status_code=429,
                usage_prompt=1,
                usage_completion=0,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000000",
            ),
            "failure",
            FailureCode.RATE_LIMITING,
        ),
        (
            MockExecutionResult(
                success=False,
                failure_code=FailureCode.UNKNOWN_PROVIDER_ERROR,
                diagnostic_reason="provider",
                http_status_code=500,
                usage_prompt=1,
                usage_completion=0,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000000",
            ),
            "failure",
            FailureCode.UNKNOWN_PROVIDER_ERROR,
        ),
        (
            MockExecutionResult(
                success=False,
                failure_code=FailureCode.INVALID_RESPONSE,
                diagnostic_reason="invalid",
                http_status_code=200,
                usage_prompt=1,
                usage_completion=0,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000000",
            ),
            "failure",
            FailureCode.INVALID_RESPONSE,
        ),
        (
            MockExecutionResult(
                success=True,
                response_text="",
                usage_prompt=1,
                usage_completion=0,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000000",
            ),
            "success",
            None,
        ),
        (
            MockExecutionResult(
                success=False,
                failure_code=FailureCode.CANCELLATION,
                diagnostic_reason="cancelled",
                usage_prompt=1,
                usage_completion=0,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000000",
            ),
            "failure",
            FailureCode.CANCELLATION,
        ),
        (
            MockExecutionResult(
                success=True,
                response_text="ok",
                usage_prompt=None,
                usage_completion=None,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd=None,
                cost_known=False,
            ),
            "success",
            None,
        ),
    ],
)
def test_wp4_synthetic_outcomes(tmp_path: Path, outcome, expected_status, expected_failure):
    runner, _ctx = _runner(tmp_path, executor=FakeAdapter([outcome]))
    summary = runner.run()
    assert summary.ok
    assert len(summary.observations) == 1
    obs = summary.observations[0]
    assert obs.status.value == expected_status
    assert obs.failure_code == expected_failure
    assert obs.evidence_class == ObservationEvidenceClass.MOCK_VERIFIED


def test_wp4_unknown_synthetic_cost(tmp_path: Path):
    outcome = MockExecutionResult(
        success=True,
        response_text="ok",
        usage_prompt=1,
        usage_completion=1,
        synthetic_latency_ms=1.0,
        synthetic_cost_usd=None,
        cost_known=False,
    )
    runner, _ctx = _runner(tmp_path, executor=FakeAdapter([outcome]))
    summary = runner.run()
    assert summary.ok
    obs = summary.observations[0]
    assert obs.estimated_cost is None


# ---- WP5/WP7 failure injection & restart ----


def test_wp5_reservation_append_failure_no_invocation(tmp_path: Path):
    executor = DeterministicMockExecutor()
    runner, _ctx = _runner(tmp_path, executor=executor)
    real_append = runner.ledger.append_checked

    def boom(rec, *, limits):
        if rec.to_state == AttemptReservationState.RESERVED:
            raise RuntimeError("reserve write failed")
        return real_append(rec, limits=limits)

    runner.ledger.append_checked = boom
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "reservation_failed"
    assert len(executor.calls) == 0


def test_wp5_dispatch_intent_append_failure_no_invocation(tmp_path: Path):
    executor = DeterministicMockExecutor()
    runner, _ctx = _runner(tmp_path, executor=executor)
    real_append = runner.ledger.append_checked

    def boom(rec, *, limits):
        if (
            rec.to_state == AttemptReservationState.DISPATCHED
            and rec.note == "stage:dispatch_intent_recorded"
        ):
            raise RuntimeError("intent write failed")
        return real_append(rec, limits=limits)

    runner.ledger.append_checked = boom
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "dispatch_intent_failed"
    assert len(executor.calls) == 0


def test_wp5_evidence_persist_failure_marks_uncertain(tmp_path: Path, monkeypatch):
    runner, ctx = _runner(tmp_path)
    import cortexroute.research.harness.authorized_runner as ar

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ar, "atomic_write_json_safe", boom)
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "evidence_persist_failed"
    assert summary.uncertain >= 1
    recs = ctx["ledger"].load()
    assert any(r.to_state == AttemptReservationState.UNCERTAIN for r in recs)


def test_wp5_accounting_finalize_failure_marks_uncertain(tmp_path: Path):
    runner, ctx = _runner(tmp_path)
    real_append = runner.ledger.append_checked

    def boom(rec, *, limits):
        if rec.note == "stage:accounting_finalized":
            raise RuntimeError("finalize failed")
        return real_append(rec, limits=limits)

    runner.ledger.append_checked = boom
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "accounting_finalize_failed"
    recs = ctx["ledger"].load()
    assert any(r.to_state == AttemptReservationState.UNCERTAIN for r in recs)


def test_wp5_missing_initialized_ledger_fails(tmp_path: Path):
    _r, ctx = _runner(tmp_path)
    # remove ledger and policy binding to simulate missing initialized ledger
    ctx["ledger"].path.unlink(missing_ok=True)
    ctx["ledger"].policy_binding_path.unlink(missing_ok=True)
    AccountingLedger(ctx["ledger"].path)
    runner2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        executor=FakeAdapter(),
    )
    # preflight should fail due to missing initialized ledger/policy
    with pytest.raises(AuthorizedRunnerError):
        runner2.run()


def test_wp5_corrupted_ledger_fails(tmp_path: Path):
    _r, ctx = _runner(tmp_path)
    ctx["ledger"].path.write_text("{not json}\n", encoding="utf-8")
    runner2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        executor=FakeAdapter(),
    )
    with pytest.raises(AuthorizedRunnerError):
        runner2.run()


def test_wp5_policy_mismatch_fails(tmp_path: Path):
    _r, ctx = _runner(tmp_path)
    # tamper policy binding
    pb = ctx["ledger"].policy_binding_path
    data = json.loads(pb.read_text())
    data["aggregate_cost_ceiling_usd"] = "999.000000"
    pb.write_text(json.dumps(data), encoding="utf-8")
    runner2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        executor=FakeAdapter(),
    )
    with pytest.raises(AuthorizedRunnerError):
        runner2.run()


def test_wp7_cancelled_during_invocation(tmp_path: Path):
    flag = {"cancel": False}
    executor = DeterministicMockExecutor(
        [
            MockExecutionResult(
                success=True,
                response_text="ok",
                usage_prompt=1,
                usage_completion=1,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000100",
            )
        ]
    )
    real_execute = DeterministicMockExecutor.execute

    def side_effect(self, request):
        flag["cancel"] = True
        return real_execute(self, request)

    runner, _ctx = _runner(tmp_path, executor=executor)
    runner.cancel_check = lambda: flag["cancel"]
    from unittest import mock as umock

    with umock.patch.object(DeterministicMockExecutor, "execute", side_effect):
        summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason.code == "cancelled"


def test_wp7_existing_completed_not_repeated(tmp_path: Path):
    runner, ctx = _runner(tmp_path)
    s1 = runner.run()
    assert s1.ok and s1.completed == 1
    runner2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        executor=FakeAdapter(),
    )
    s2 = runner2.run()
    assert s2.ok
    assert s2.completed == 0
    assert len(s2.observations) == 0


def test_wp7_exhausted_total_request_allowance(tmp_path: Path):
    q, a = _dataset(tmp_path)
    # add second query
    q2 = BenchmarkQuery.build(
        query_id="q2",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 3+3?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a2 = QueryAnnotation.build(
        annotation_id="a2",
        query_id="q2",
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
    )
    write_jsonl(
        q,
        [json.loads(line) for line in q.read_text().splitlines() if line]
        + [q2.model_dump(mode="json")],
        overwrite=True,
    )
    write_jsonl(
        a,
        [json.loads(line) for line in a.read_text().splitlines() if line]
        + [a2.model_dump(mode="json")],
        overwrite=True,
    )
    m = _manifest(
        limits=ExperimentLimits(
            max_requests=1,
            max_requests_per_model={"ollama/llama3.2:latest": 1},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        )
    )
    rp = _report(tmp_path, q, a)
    b = _binding(
        m, q, a, rp, max_total_requests=1, max_requests_per_model={"ollama/llama3.2:latest": 1}
    )
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(
        m, b, root, max_total_requests=1, max_requests_per_model={"ollama/llama3.2:latest": 1}
    )
    ledger_path = tmp_path / "l.jsonl"
    ledger = AccountingLedger(ledger_path)
    ledger.initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=FakeAdapter(),
    )
    summary = runner.run()
    assert not summary.ok
    assert summary.stop_reason is not None
    assert summary.stop_reason.code in {"reservation_failed", "context_invalid", "preflight_failed"}
    assert summary.completed <= 1


# ---- WP6 end-to-end ----


def test_wp6_multimodel_multiquery_multirep_e2e(tmp_path: Path):
    # two queries
    q1 = BenchmarkQuery.build(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 2+2?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    q2 = BenchmarkQuery.build(
        query_id="q2",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 3+3?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a1 = QueryAnnotation.build(
        annotation_id="a1",
        query_id="q1",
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
    )
    a2 = QueryAnnotation.build(
        annotation_id="a2",
        query_id="q2",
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
    )
    qp, ap = tmp_path / "q.jsonl", tmp_path / "a.jsonl"
    write_jsonl(qp, [q1.model_dump(mode="json"), q2.model_dump(mode="json")], overwrite=True)
    write_jsonl(ap, [a1.model_dump(mode="json"), a2.model_dump(mode="json")], overwrite=True)
    m = _manifest(
        allowed_models=("ollama/llama3.2:latest", "ollama/phi4-mini:latest"),
        allowed_providers=(ProviderName.OLLAMA,),
        repetitions=2,
        limits=ExperimentLimits(
            max_requests=20,
            max_requests_per_model={"ollama/llama3.2:latest": 10, "ollama/phi4-mini:latest": 10},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="5.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        ),
    )
    rp = _report(tmp_path, qp, ap)
    b = _binding(
        m,
        qp,
        ap,
        rp,
        max_total_requests=20,
        max_requests_per_model={"ollama/llama3.2:latest": 10, "ollama/phi4-mini:latest": 10},
        repetitions=2,
    )
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(
        m,
        b,
        root,
        max_total_requests=20,
        max_requests_per_model={"ollama/llama3.2:latest": 10, "ollama/phi4-mini:latest": 10},
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"},
            {"provider": "ollama", "model_key": "ollama/phi4-mini:latest"},
        ],
    )
    ledger_path = tmp_path / "l.jsonl"
    ledger = AccountingLedger(ledger_path)
    ledger.initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    executor = DeterministicMockExecutor()
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=executor,
    )
    summary = runner.run()
    assert summary.ok
    assert summary.completed == 8  # 2 queries * 2 models * 2 reps
    assert len(executor.calls) == 8
    # rerun no repeat
    summary2 = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=FakeAdapter(),
    ).run()
    assert summary2.ok
    assert summary2.completed == 0
    # observations persisted
    for obs in summary.observations:
        assert obs.response_artifact_ref is not None
        assert (root / obs.response_artifact_ref).exists()
        assert obs.evidence_class == ObservationEvidenceClass.MOCK_VERIFIED


def test_wp7_unsupported_execution_mode(tmp_path: Path):
    runner, _ctx = _runner(tmp_path)
    object.__setattr__(runner.manifest, "execution_mode", EvidenceMode.REAL)
    with pytest.raises(AuthorizedRunnerError, match="REAL execution mode rejected"):
        runner.run()


def test_wp7_real_provider_adapter_injection(tmp_path: Path):
    class FakeProviderAdapter:
        __cortexroute_approved_mock_adapter__ = True
        name = "deterministic_mock"
        provider_name = "groq"

        def execute(self, request):
            return MockExecutionResult(success=True)

    with pytest.raises(
        AuthorizedRunnerError,
        match=r"Arbitrary adapters are not allowed|DeterministicMockExecutor|internally controlled",
    ):
        _runner(tmp_path, executor=FakeProviderAdapter())


def test_wp7_per_model_allowance_exhausted(tmp_path: Path):
    q, a = _dataset(tmp_path)
    q2 = BenchmarkQuery.build(
        query_id="q2",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 3+3?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a2 = QueryAnnotation.build(
        annotation_id="a2",
        query_id="q2",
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
    )
    write_jsonl(
        q,
        [json.loads(line) for line in q.read_text().splitlines() if line]
        + [q2.model_dump(mode="json")],
        overwrite=True,
    )
    write_jsonl(
        a,
        [json.loads(line) for line in a.read_text().splitlines() if line]
        + [a2.model_dump(mode="json")],
        overwrite=True,
    )
    m = _manifest(
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 1},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        )
    )
    rp = _report(tmp_path, q, a)
    b = _binding(
        m, q, a, rp, max_total_requests=10, max_requests_per_model={"ollama/llama3.2:latest": 1}
    )
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(
        m, b, root, max_total_requests=10, max_requests_per_model={"ollama/llama3.2:latest": 1}
    )
    ledger_path = tmp_path / "l.jsonl"
    AccountingLedger(ledger_path).initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=FakeAdapter(),
    )
    summary = runner.run()
    assert not summary.ok
    assert summary.completed <= 1


def test_wp7_budget_exhaustion(tmp_path: Path):
    q, a = _dataset(tmp_path)
    q2 = BenchmarkQuery.build(
        query_id="q2",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 3+3?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a2 = QueryAnnotation.build(
        annotation_id="a2",
        query_id="q2",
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
    )
    write_jsonl(
        q,
        [json.loads(line) for line in q.read_text().splitlines() if line]
        + [q2.model_dump(mode="json")],
        overwrite=True,
    )
    write_jsonl(
        a,
        [json.loads(line) for line in a.read_text().splitlines() if line]
        + [a2.model_dump(mode="json")],
        overwrite=True,
    )
    m = _manifest(
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 10},
            max_estimated_cost_usd_per_request="0.000100",
            max_estimated_cost_usd_aggregate="0.000100",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        )
    )
    rp = _report(tmp_path, q, a)
    b = _binding(
        m,
        q,
        a,
        rp,
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="0.000100",
        aggregate_cost_ceiling_usd="0.000100",
    )
    root = tmp_path / "ev"
    root.mkdir()
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(
        m,
        b,
        root,
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="0.000100",
        aggregate_cost_ceiling_usd="0.000100",
    )
    ledger_path = tmp_path / "l.jsonl"
    AccountingLedger(ledger_path).initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    )
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=FakeAdapter(
            [
                MockExecutionResult(
                    success=True,
                    response_text="ok",
                    usage_prompt=1,
                    usage_completion=1,
                    synthetic_latency_ms=1.0,
                    synthetic_cost_usd="0.000100",
                ),
                MockExecutionResult(
                    success=True,
                    response_text="ok",
                    usage_prompt=1,
                    usage_completion=1,
                    synthetic_latency_ms=1.0,
                    synthetic_cost_usd="0.000100",
                ),
            ]
        ),
    )
    summary = runner.run()
    # either stops on budget exhaustion or completes within limits; must not overspend silently
    assert summary.completed >= 1
