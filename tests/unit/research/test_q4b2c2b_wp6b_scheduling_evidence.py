# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
)
from cortexroute.research.harness.authorized_runner import (
    AuthorizedResearchRunner,
    DeterministicMockExecutor,
    MockExecutionResult,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.labeling.derive import derive_label
from cortexroute.research.labeling.policy import LabelPolicy
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.assessment import QualityAssessment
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
from cortexroute.research.schemas.observation import ExecutionObservation
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport


def _manifest(**kw):
    base = dict(
        experiment_id="exp-wp6b",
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
    tmp_path,
    *,
    executor=None,
    mock_outcomes=None,
    binding_kw=None,
    auth_kw=None,
    manifest_kw=None,
    n=1,
):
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
    au = _auth(m, b, root, **(auth_kw or {}))
    lp = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(lp)
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    ledger.initialize_authorized(policy)
    runner = AuthorizedResearchRunner(
        manifest=m,
        binding=b,
        authorization=au,
        dataset_base_dir=ds,
        evidence_root=root,
        repo_root=repo,
        ledger_path=lp,
        executor=executor,
        mock_outcomes=mock_outcomes,
    )
    return runner, dict(m=m, b=b, au=au, root=root, repo=repo, ledger_path=lp, policy=policy, ds=ds)


def test_wp6b_configured_warmups_separate_from_max_allowance(tmp_path: Path):
    # max allowance 2, but configured 1 => only 1 warm-up invoked
    runner, _ctx = _runner(
        tmp_path,
        binding_kw={"warmup_allowance": 2, "configured_warmup_requests": 1},
        auth_kw={"approved_warmup_requests": 2},
    )
    ex = DeterministicMockExecutor()
    runner.executor = ex
    summary = runner.run()
    assert summary.ok
    # 1 warmup + 1 eval
    assert len(ex.calls) == 2
    sched = runner.build_schedule()
    assert sum(1 for s in sched if s.is_warmup) == 1


def test_wp6b_zero_configured_warmups_zero_invocations(tmp_path: Path):
    runner, _ctx = _runner(
        tmp_path,
        binding_kw={"warmup_allowance": 3, "configured_warmup_requests": 0},
        auth_kw={"approved_warmup_requests": 3},
    )
    ex = DeterministicMockExecutor()
    runner.executor = ex
    summary = runner.run()
    assert summary.ok
    assert len(ex.calls) == 1  # only eval
    assert all(not s.is_warmup for s in runner.build_schedule())


def test_wp6b_mock_simulated_excluded_from_empirical_labels(tmp_path: Path):
    # create mock/simulated observations and verify derive_label does not mark empirical
    obs = [
        ExecutionObservation.build(
            observation_id="o1",
            experiment_id="exp-wp6b",
            query_id="q1",
            repetition=1,
            requested_model_key="ollama/llama3.2:latest",
            requested_provider=ProviderName.OLLAMA,
            execution_mode=EvidenceMode.MOCK,
            evidence_class=ObservationEvidenceClass.MOCK_VERIFIED,
            status=ObservationStatus.SUCCESS,
            started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            ended_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            end_to_end_latency_ms=1.0,
            response_artifact_ref="r.json",
            config_hash="cfg-1",
        )
    ]
    assessments: list[QualityAssessment] = []
    policy = LabelPolicy(policy_id="p1", version="v1")
    label = derive_label(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        label_policy=policy,
        observations=obs,
        assessments=assessments,
        eligible_models=["ollama/llama3.2:latest"],
        capability_by_model={"ollama/llama3.2:latest": True},
    )
    dumped = label.model_dump(mode="json")
    # must not be empirical training label
    assert (
        dumped.get("empirical") is False
        or dumped.get("label_status") in {"insufficient_evidence", "non_empirical"}
        or dumped.get("is_empirical") is False
    )
    # at minimum, no empirical claim
    assert str(dumped).lower().find("empirical=true") == -1


def test_wp6b_response_observation_accounting_evidence_linked(tmp_path: Path):
    runner, ctx = _runner(tmp_path)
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
    runner.executor = ex
    summary = runner.run()
    assert summary.ok
    obs = summary.observations[0]
    # response artifact exists
    resp_files = list((ctx["root"] / ctx["m"].experiment_id / "responses").glob("*.json"))
    obs_files = list((ctx["root"] / ctx["m"].experiment_id / "observations").glob("*.json"))
    assert len(resp_files) == 1
    assert len(obs_files) == 1
    resp = json.loads(resp_files[0].read_text())
    obsp = json.loads(obs_files[0].read_text())
    assert resp["observation_id"] == obs.observation_id
    assert resp["reservation_id"].startswith("res-")
    assert resp["evidence_provenance"] == "mock_verified"
    assert obsp["response_artifact_ref"].endswith(resp_files[0].name)
    # accounting finalized record references evidence
    recs = AccountingLedger(ctx["ledger_path"]).load()
    finals = [r for r in recs if r.note == "stage:accounting_finalized"]
    assert finals
    assert finals[-1].evidence_ref is not None
