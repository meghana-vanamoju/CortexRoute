# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingLimits,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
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


def _manifest(**kw: object) -> ExperimentManifest:
    base = dict(
        experiment_id="exp-q3",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.SIMULATION,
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


def _binding(m: ExperimentManifest, q_path: Path, a_path: Path) -> ExperimentInputBinding:
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    return ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q_path.name,
        query_dataset_sha256=sha256_file(q_path),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(q_records),
        annotation_dataset_path=a_path.name,
        annotation_dataset_sha256=sha256_file(a_path),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(a_records),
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


def _auth(
    m: ExperimentManifest, b: ExperimentInputBinding, root: Path, **kw: object
) -> ResearchExecutionAuthorization:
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


def _rec(seq, tx, obs, from_state, to_state, **kw):
    base = dict(
        seq=seq,
        transaction_id=tx,
        experiment_id="exp-q3",
        reservation_id=f"res-{seq}",
        observation_key=obs,
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=from_state,
        to_state=to_state,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return AccountingRecord.build(**base)


def _policy(m, b, a) -> AccountingPolicyBinding:
    return AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=a)


def test_wp2_restart_identical_limits(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    p = _policy(m, b, a)
    ledger1 = AccountingLedger(tmp_path / "l.jsonl")
    ledger1.bind_authorized(p)
    ledger1.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=p.to_limits()
    )
    ledger2 = AccountingLedger(tmp_path / "l.jsonl")
    ledger2.bind_authorized(p)
    assert ledger2.summary().total_requests == 1


def test_wp2_restart_increased_aggregate_budget_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    p = _policy(m, b, a)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(p)
    a2 = _auth(m, b, root, aggregate_cost_ceiling_usd="99.00")
    p2 = _policy(m, b, a2)
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(p2)


def test_wp2_restart_increased_per_request_budget_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    a2 = _auth(m, b, root, per_request_cost_ceiling_usd="9.00", aggregate_cost_ceiling_usd="99.00")
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a2))


def test_wp2_restart_increased_total_request_allowance_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    a2 = _auth(m, b, root, max_total_requests=999)
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a2))


def test_wp2_restart_increased_per_model_allowance_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    a2 = _auth(
        m, b, root, max_total_requests=999, max_requests_per_model={"ollama/llama3.2:latest": 999}
    )
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a2))


def test_wp2_restart_increased_warmup_allowance_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    a2 = _auth(m, b, root, approved_warmup_requests=99)
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a2))


def test_wp2_restart_changed_provider_model_pairs_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    a2 = _auth(
        m,
        b,
        root,
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"},
            {"provider": "groq", "model_key": "groq/openai/gpt-oss-20b"},
        ],
    )
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a2))


def test_wp2_restart_different_authorization_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    a2 = _auth(m, b, root, approval_id="ra-002")
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a2))


def test_wp2_restart_changed_manifest_binding_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    # different binding id changes checksum
    q_records = [json.loads(line) for line in q.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in an.read_text().splitlines() if line.strip()]
    b2 = ExperimentInputBinding.build(
        binding_id="b2",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q.name,
        query_dataset_sha256=sha256_file(q),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(q_records),
        annotation_dataset_path=an.name,
        annotation_dataset_sha256=sha256_file(an),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(a_records),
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
    a2 = _auth(m, b2, root, binding_sha256=b2.checksum_sha256)
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b2, a2))


def test_wp2_restart_expired_authorization_rejected_by_preflight(tmp_path: Path) -> None:
    # Expiry is enforced by preflight/authorization validation; ledger stores policy identity.
    from cortexroute.research.harness.preflight import run_offline_preflight

    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    a = _auth(m, b, root, expires_at_utc=datetime(2026, 1, 2, tzinfo=UTC))
    result = run_offline_preflight(
        manifest=m,
        binding=b,
        authorization=a,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        now_utc=datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert any(i.code == "authorization_invalid" for i in result.issues)


def test_wp2_restart_without_authorization_rejected(tmp_path: Path) -> None:
    from cortexroute.research.harness.preflight import run_offline_preflight

    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    result = run_offline_preflight(
        manifest=m,
        binding=b,
        authorization=None,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
    )
    assert any(i.code == "authorization_missing" for i in result.issues)


def test_wp2_reuse_across_experiments_rejected(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m, b, a))
    m2 = _manifest(experiment_id="exp-q3-other")
    b2 = _binding(m2, q, an)
    a2 = _auth(m2, b2, root, approval_id="ra-002")
    with pytest.raises(AccountingError, match=r"binding mismatch|cannot replace"):
        AccountingLedger(tmp_path / "l.jsonl").bind_authorized(_policy(m2, b2, a2))


def test_wp2_unbound_accounting_method_cannot_bypass_authorized_binding(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    a = _auth(m, b, root)
    p = _policy(m, b, a)
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    ledger.bind_authorized(p)
    # try appending with more permissive limits through append_checked
    permissive = AccountingLimits(
        max_total_requests=999,
        max_requests_per_model={"ollama/llama3.2:latest": 999},
        per_request_cost_ceiling_usd=Decimal("99"),
        aggregate_cost_ceiling_usd=Decimal("999"),
        max_warmup_requests=99,
    )
    with pytest.raises(
        AccountingError, match=r"do not match bound authorization limits|binding mismatch"
    ):
        ledger.append_checked(
            _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=permissive
        )
