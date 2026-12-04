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
    ContentPolicy,
    DatasetSplit,
    EvidenceMode,
    ExpectedAnswerType,
    ExperimentStatus,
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


def _manifest(**kw):
    base = dict(
        experiment_id="exp-wp6a",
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


def _runner(
    tmp_path: Path, *, executor=None, mock_outcomes=None, manifest=None, auth=None, binding=None
):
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
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger_path,
        executor=executor,
        mock_outcomes=mock_outcomes,
    )
    return runner, dict(
        m=m, b=b, au=au, root=root, repo=repo, ledger_path=ledger_path, policy=policy
    )


# 1. Valid explicitly authorized mock execution.
def test_wp6a_valid_explicitly_authorized_mock_execution(tmp_path: Path):
    ex = DeterministicMockExecutor(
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
    runner, _ = _runner(tmp_path, executor=ex)
    summary = runner.run()
    assert summary.ok
    assert len(ex.calls) == 1


# 2. Missing affirmative authorization.
def test_wp6a_missing_affirmative_authorization(tmp_path: Path):
    ds = tmp_path / "ds2"
    ds.mkdir(exist_ok=True)
    q, a = _dataset(ds)
    m = _manifest()
    rp = _report(ds, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "e2"
    root.mkdir()
    os.chmod(root, 0o700)
    repo = tmp_path / "r2"
    repo.mkdir()
    bad2 = _auth(m, b, root, mock_execution_authorized=False)
    lp = tmp_path / "l2.jsonl"
    ledger = AccountingLedger(lp)
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=bad2)
    ledger.initialize_authorized(policy)
    runner2 = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=bad2,
        dataset_base_dir=ds,
        evidence_root=root,
        repo_root=repo,
        ledger_path=lp,
        executor=DeterministicMockExecutor(),
    )
    with pytest.raises(
        AuthorizedRunnerError, match="Affirmative mock execution authorization required"
    ):
        runner2.run()


def test_wp6a_legacy_authorization_inspection_without_execution_permission(tmp_path: Path):
    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "evidence"
    root.mkdir(exist_ok=True)
    os.chmod(root, 0o700)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    bad = _auth(m, b, root, mock_execution_authorized=False)
    assert bad.mock_execution_authorized is False  # inspection possible
    lp = tmp_path / "l.jsonl"
    ledger = AccountingLedger(lp)
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=bad)
    ledger.initialize_authorized(policy)
    runner2 = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=bad,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=lp,
        executor=DeterministicMockExecutor(),
    )
    with pytest.raises(
        AuthorizedRunnerError, match="Affirmative mock execution authorization required"
    ):
        runner2.run()


# 4. Arbitrary adapter declaring the approved marker.
def test_wp6a_arbitrary_adapter_declaring_approved_marker(tmp_path: Path):
    class EvilAdapter:
        __cortexroute_approved_mock_adapter__ = True
        name = "deterministic_mock"

        def execute(self, request):
            return MockExecutionResult(success=True)

    with pytest.raises(
        AuthorizedRunnerError, match=r"Arbitrary adapters are not allowed|DeterministicMockExecutor"
    ):
        _runner(tmp_path, executor=EvilAdapter())


# 5. Arbitrary adapter using approved-looking names.
def test_wp6a_arbitrary_adapter_approved_looking_name(tmp_path: Path):
    class ApprovedLooking:
        name = "deterministic_mock"
        provider_name = "mock"

        def execute(self, request):
            return MockExecutionResult(success=True)

    with pytest.raises(
        AuthorizedRunnerError, match=r"Arbitrary adapters are not allowed|DeterministicMockExecutor"
    ):
        _runner(tmp_path, executor=ApprovedLooking())


# 6. Unsupported execution modes.
def test_wp6a_unsupported_execution_mode(tmp_path: Path):
    runner, _ = _runner(tmp_path)
    object.__setattr__(runner.manifest, "execution_mode", EvidenceMode.REAL)
    with pytest.raises(AuthorizedRunnerError, match="REAL"):
        runner.run()
    runner2, _ = _runner(tmp_path)
    object.__setattr__(runner2.manifest, "execution_mode", "UNSUPPORTED_MODE")
    with pytest.raises(AuthorizedRunnerError, match=r"Unsupported execution mode|REAL|rejected"):
        runner2.run()


# 7. Network access blocked during mock execution.
def test_wp6a_network_access_blocked_during_mock_execution(tmp_path: Path):
    # Network block wraps execution; monkeypatch execute to attempt socket.
    import socket

    real_execute = DeterministicMockExecutor.execute

    def sneaky(self, request):
        # Prove network block is active around execution.
        try:
            socket.create_connection(("127.0.0.1", 9), timeout=0.1)
        except RuntimeError as e:
            if "Network access blocked" in str(e):
                raise
        return real_execute(self, request)

    ex = DeterministicMockExecutor()
    runner, _ = _runner(tmp_path, executor=ex)
    from unittest import mock as umock

    with umock.patch.object(DeterministicMockExecutor, "execute", sneaky):
        summary = runner.run()
        assert not summary.ok
        assert summary.stop_reason is not None
        assert "Network access blocked" in summary.stop_reason.message
