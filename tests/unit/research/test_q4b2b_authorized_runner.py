# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import json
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
from cortexroute.research.harness.authorized_runner import (
    AuthorizedResearchRunner,
    AuthorizedRunnerError,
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


class FakeAdapter:
    name = "deterministic_mock"

    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def execute(self, request):
        self.calls.append(request)
        if self.results:
            return self.results.pop(0)
        return MockExecutionResult(
            success=True,
            response_text="ok",
            usage_prompt=1,
            usage_completion=1,
            synthetic_latency_ms=1.0,
            synthetic_cost_usd="0.000100",
        )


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
    )
    base.update(kw)
    return ResearchExecutionAuthorization.build(**base)


def _runner(tmp_path: Path, adapter=None, manifest=None, auth=None, binding=None):
    q, a = _dataset(tmp_path)
    m = manifest or _manifest()
    rp = _report(tmp_path, q, a)
    b = binding or _binding(m, q, a, rp)
    root = tmp_path / "evidence"
    root.mkdir(exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    au = auth or _auth(m, b, root)
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(ledger_path)
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    ledger.initialize_authorized(policy)
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        adapter=adapter or FakeAdapter(),
    )
    return runner, dict(
        q=q, a=a, m=m, b=b, root=root, repo=repo, auth=au, ledger=ledger, policy=policy
    )


def test_wp1_rejects_real_mode(tmp_path: Path):
    q, a = _dataset(tmp_path)
    _ = _manifest(execution_mode=EvidenceMode.MOCK)
    # REAL manifest build rejects REAL+dry_run; construct explicitly below.
    # construct a REAL-like attempt by bypassing; easier test: runner rejects REAL
    m_real = _manifest(execution_mode=EvidenceMode.MOCK)
    rp = _report(tmp_path, q, a)
    b = _binding(m_real, q, a, rp)
    root = tmp_path / "ev"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(m_real, b, root)
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    ledger.initialize_authorized(
        AccountingPolicyBinding.from_authorization(manifest=m_real, binding=b, authorization=au)
    )
    # mutate manifest is impossible (frozen), so create REAL manifest with dry_run false
    m2 = ExperimentManifest.build(
        **{
            **m_real.model_dump(mode="json"),
            "execution_mode": EvidenceMode.REAL,
            "authorization": {**m_real.authorization.model_dump(mode="json"), "dry_run": False},
            "checksum_sha256": "0" * 64,
        }
    )
    runner = AuthorizedResearchRunner(
        manifest=m2,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=tmp_path / "l.jsonl",
        adapter=FakeAdapter(),
    )
    with pytest.raises(AuthorizedRunnerError, match="REAL"):
        runner.run()


def test_wp1_rejects_live_adapter_name(tmp_path: Path):
    class LiveAdapter:
        name = "live_groq"

        def execute(self, request):
            return MockExecutionResult(success=True)

    runner, _ = _runner(tmp_path, adapter=LiveAdapter())
    with pytest.raises(AuthorizedRunnerError, match=r"Live|real|adapter"):
        runner.run()


def test_basic_mock_run_success(tmp_path: Path):
    adapter = FakeAdapter()
    runner, _ctx = _runner(tmp_path, adapter=adapter)
    summary = runner.run()
    assert summary.ok
    assert summary.completed == 1
    assert summary.failed == 0
    assert len(summary.observations) == 1
    obs = summary.observations[0]
    assert obs.evidence_class == ObservationEvidenceClass.MOCK_VERIFIED
    assert obs.execution_mode == EvidenceMode.MOCK
    assert len(adapter.calls) == 1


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
    b = _binding(m, q, a, rp, warmup_allowance=1)
    root = tmp_path / "ev"
    root.mkdir()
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
        adapter=FakeAdapter(),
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

    class InspectAdapter:
        name = "deterministic_mock"

        def __init__(self, ledger_path):
            self.ledger_path = ledger_path

        def execute(self, request):
            recs = AccountingLedger(self.ledger_path).load()
            events.extend([(r.to_state.value, r.note) for r in recs])
            return MockExecutionResult(
                success=True,
                response_text="ok",
                usage_prompt=1,
                usage_completion=1,
                synthetic_latency_ms=1.0,
                synthetic_cost_usd="0.000100",
            )

    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "ev"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    au = _auth(m, b, root)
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
        adapter=InspectAdapter(ledger_path),
    )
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
    class BoomAdapter:
        name = "deterministic_mock"

        def execute(self, request):
            raise RuntimeError("boom")

    runner, ctx = _runner(tmp_path, adapter=BoomAdapter())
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
    class BoomAdapter:
        name = "deterministic_mock"

        def execute(self, request):
            raise RuntimeError("boom")

    runner, ctx = _runner(tmp_path, adapter=BoomAdapter())
    s1 = runner.run()
    assert not s1.ok and s1.uncertain == 1
    # rerun with good adapter should fail closed
    runner2, _ = _runner(tmp_path, adapter=FakeAdapter())
    # reuse same ledger/evidence? easier to build new runner pointing at same paths
    runner2 = AuthorizedResearchRunner(
        manifest=ctx["m"],
        binding=ctx["b"],
        authorization=ctx["auth"],
        dataset_base_dir=tmp_path,
        evidence_root=ctx["root"],
        repo_root=ctx["repo"],
        ledger_path=ctx["ledger"].path,
        adapter=FakeAdapter(),
    )
    with pytest.raises(
        AuthorizedRunnerError, match=r"durability_uncertainty|uncertain|Preflight failed"
    ):
        runner2.run()


def test_wp8_end_to_end_mock_workflow(tmp_path: Path):
    adapter = FakeAdapter(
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
    runner, ctx = _runner(tmp_path, adapter=adapter)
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
        adapter=FakeAdapter(),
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
