# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import json
import multiprocessing as mp
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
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

spawn = mp.get_context("spawn")


def _manifest(**kw):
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


def _binding(m, q, a):
    qr = [json.loads(line) for line in q.read_text().splitlines() if line.strip()]
    ar = [json.loads(line) for line in a.read_text().splitlines() if line.strip()]
    return ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q.name,
        query_dataset_sha256=sha256_file(q),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path=a.name,
        annotation_dataset_sha256=sha256_file(a),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(ar),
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


def _policy(m, b, a):
    return AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=a)


def _rec(seq, tx, obs, fs, ts, **kw):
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
        from_state=fs,
        to_state=ts,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return AccountingRecord.build(**base)


def test_wp3_new_experiment_initialization(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    ledger.initialize_authorized(p)
    assert ledger.policy_binding_path.exists()
    assert (tmp_path / "l.jsonl").exists()
    assert ledger.load() == []


def test_wp3_restart_initialized_empty_ledger(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    AccountingLedger(tmp_path / "l.jsonl").initialize_authorized(p)
    ledger2 = AccountingLedger(tmp_path / "l.jsonl")
    ledger2.bind_authorized(p)
    assert ledger2.load() == []


def test_wp3_restart_initialized_nonempty_ledger(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    ledger1 = AccountingLedger(tmp_path / "l.jsonl")
    ledger1.initialize_authorized(p)
    ledger1.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=p.to_limits()
    )
    ledger2 = AccountingLedger(tmp_path / "l.jsonl")
    ledger2.bind_authorized(p)
    assert ledger2.summary().total_requests == 1


def test_wp3_missing_initialized_ledger_fails_closed(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    ledger1 = AccountingLedger(tmp_path / "l.jsonl")
    ledger1.initialize_authorized(p)
    (tmp_path / "l.jsonl").unlink()
    with pytest.raises(AccountingError, match="Missing initialized ledger"):
        AccountingLedger(tmp_path / "l.jsonl").load()


def test_wp3_missing_or_corrupted_initialization_metadata(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    ledger1 = AccountingLedger(tmp_path / "l.jsonl")
    ledger1.initialize_authorized(p)
    ledger1.policy_binding_path.write_text("{bad", encoding="utf-8")
    with pytest.raises(AccountingError, match="Invalid accounting policy binding"):
        AccountingLedger(tmp_path / "l.jsonl").load_policy_binding()


def _init_worker(path: str, payload: dict) -> None:
    from pathlib import Path

    from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding

    b = AccountingPolicyBinding.model_validate(payload)
    try:
        AccountingLedger(Path(path)).initialize_authorized(b)
    except Exception:  # noqa: BLE001
        pass


def test_wp3_concurrent_initialization(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    payload = p.model_dump(mode="json")
    procs = [
        spawn.Process(target=_init_worker, args=(str(tmp_path / "l.jsonl"), payload))
        for _ in range(2)
    ]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(10)
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    ledger.bind_authorized(p)
    assert ledger.policy_binding_path.exists()


def test_wp3_initialization_with_mismatched_experiment_identity(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    AccountingLedger(tmp_path / "l.jsonl").initialize_authorized(p)
    m2 = _manifest(experiment_id="exp-other")
    b2 = _binding(m2, q, an)
    a2 = _auth(m2, b2, root, approval_id="ra2")
    with pytest.raises(AccountingError, match="binding mismatch"):
        AccountingLedger(tmp_path / "l.jsonl").initialize_authorized(_policy(m2, b2, a2))


def test_wp3_initialization_with_mismatched_accounting_limits(tmp_path: Path) -> None:
    q, an = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q, an)
    root = tmp_path / "ev"
    root.mkdir()
    p = _policy(m, b, _auth(m, b, root))
    AccountingLedger(tmp_path / "l.jsonl").initialize_authorized(p)
    a2 = _auth(m, b, root, aggregate_cost_ceiling_usd="99.00")
    with pytest.raises(AccountingError, match="binding mismatch"):
        AccountingLedger(tmp_path / "l.jsonl").initialize_authorized(_policy(m, b, a2))


def test_wp3_existing_legacy_ledger_without_initialization_metadata(tmp_path: Path) -> None:
    # legacy ledger has no policy binding file - should remain readable
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    rec = _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED)
    # write legacy record directly
    (tmp_path / "l.jsonl").write_text(
        json.dumps(rec.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    recs = ledger.load()
    assert len(recs) == 1
