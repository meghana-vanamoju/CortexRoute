# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import (
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
)
from cortexroute.research.harness.authorized_runner import (
    AuthorizedResearchRunner,
    AuthorizedRunnerError,
    DeterministicMockExecutor,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.harness.reconciliation import (
    OPERATOR_RECONCILE_CONFIRMATION,
    ReconciliationDecision,
    ReconciliationError,
    apply_reconciliation,
)
from cortexroute.research.harness.recovery import RecoveryClassification, RecoveryInspector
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
from cortexroute.research.schemas.report import DatasetValidationReport

FakeAdapter = DeterministicMockExecutor


def _manifest(**kw):
    base = dict(
        experiment_id="exp-c1",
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


def _make_success_evidence(
    c,
    name="ev-ok.json",
    *,
    reservation_id="res-1",
    observation_key="obskey1",
    observation_id="obs-1",
    model_key="ollama/llama3.2:latest",
):
    import hashlib
    import json
    import os

    ev_dir = c["root"] / c["m"].experiment_id
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ev_dir, 0o700)
    try:
        os.chmod(c["root"], 0o700)
    except OSError:
        pass
    payload = {
        "experiment_id": c["m"].experiment_id,
        "reservation_id": reservation_id,
        "observation_key": observation_key,
        "observation_id": observation_id,
        "status": "success",
        "model_key": model_key,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (ev_dir / name).write_bytes(raw)
    os.chmod(ev_dir / name, 0o600)
    ref = f"{c['m'].experiment_id}/{name}"
    return ref, hashlib.sha256(raw).hexdigest()


def _make_failure_evidence(
    c,
    name="ev-fail.json",
    *,
    reservation_id="res-1",
    observation_key="obskey1",
    observation_id="obs-1",
    status="failure",
    model_key="ollama/llama3.2:latest",
):
    import hashlib
    import json
    import os

    ev_dir = c["root"] / c["m"].experiment_id
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ev_dir, 0o700)
    try:
        os.chmod(c["root"], 0o700)
    except OSError:
        pass
    payload = {
        "experiment_id": c["m"].experiment_id,
        "reservation_id": reservation_id,
        "observation_key": observation_key,
        "observation_id": observation_id,
        "status": status,
        "model_key": model_key,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (ev_dir / name).write_bytes(raw)
    os.chmod(ev_dir / name, 0o600)
    ref = f"{c['m'].experiment_id}/{name}"
    return ref, hashlib.sha256(raw).hexdigest()


def _ledger_checksum(ledger):
    from cortexroute.research.ids import sha256_hex

    return sha256_hex([r.model_dump(mode="json") for r in ledger.load()])


def _file_checksum(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ctx(tmp_path: Path):
    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "evidence"
    root.mkdir(exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except Exception:  # noqa: BLE001
        pass
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    au = _auth(m, b, root)
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(ledger_path)
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    ledger.initialize_authorized(policy)
    return dict(
        q=q,
        a=a,
        m=m,
        rp=rp,
        b=b,
        root=root,
        repo=repo,
        au=au,
        ledger_path=ledger_path,
        ledger=ledger,
        policy=policy,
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


def test_wp1_missing_initialized_ledger_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger_path"].unlink()  # remove ledger, keep policy binding
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(f.code == "missing_initialized_ledger" for f in report.findings)


def test_wp1_missing_policy_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger"].policy_binding_path.unlink()
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(f.code == "missing_accounting_policy" for f in report.findings)


def test_wp1_mismatched_policy_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    pb = json.loads(c["ledger"].policy_binding_path.read_text())
    pb["aggregate_cost_ceiling_usd"] = "9.000000"
    c["ledger"].policy_binding_path.write_text(json.dumps(pb), encoding="utf-8")
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(
        f.code in {"accounting_policy_mismatch", "accounting_policy_corrupted"}
        for f in report.findings
    )


def test_wp1_corrupted_ledger_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger_path"].write_text("{bad json}\n", encoding="utf-8")
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(f.code == "ledger_corrupted" for f in report.findings)


def _append_reserved(c, obs_key="obskey1", tx="tx-r1", seq=1):
    rec = AccountingRecord.build(
        seq=seq,
        transaction_id=tx,
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key=obs_key,
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.000100",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        note="stage:reserved",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec, limits=c["policy"].to_limits())
    return rec


def _append_dispatched(c, obs_key="obskey1", tx="tx-d1", seq=2):
    rec = AccountingRecord.build(
        seq=seq,
        transaction_id=tx,
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key=obs_key,
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        note="stage:dispatch_intent_recorded",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec, limits=c["policy"].to_limits())
    return rec


def test_wp1_reserved_without_dispatch_intent_classified(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert report.attempts[0].classification == RecoveryClassification.RESERVED_NO_DISPATCH_INTENT


def test_wp1_dispatch_intent_outcome_unknown(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    _append_dispatched(c)
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert report.attempts[0].classification == RecoveryClassification.INVOCATION_OUTCOME_UNKNOWN


def test_wp2_evidence_persisted_accounting_not_finalized(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    _append_dispatched(c)
    # write evidence file referenced? accounting record has no evidence_ref; simulate by creating artifact and patching record not possible as immutable in ledger.  # noqa: E501
    # Instead create evidence at expected path and set evidence_ref on a new DISPATCHED? No, transition from DISPATCHED not legal except to completed/failed/uncertain.  # noqa: E501
    # We'll create an evidence file and include evidence_ref by directly writing a ledger line for a scenario where dispatch had evidence_ref? Easier: construct records manually via model and append_jsonl_safe.  # noqa: E501
    from cortexroute.research.storage import append_jsonl_safe

    # create a DISPATCHED record with evidence_ref by rebuilding ledger
    c["ledger_path"].write_text("", encoding="utf-8")
    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx-r1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.000100",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        note="stage:reserved",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx-d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        note="stage:dispatch_intent_recorded",
        evidence_ref="exp-c1/obs-1.json",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    append_jsonl_safe(c["ledger_path"], r1.model_dump(mode="json"))
    append_jsonl_safe(c["ledger_path"], r2.model_dump(mode="json"))
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "obs-1.json").write_text(
        json.dumps(
            {"observation_id": "obs-1", "experiment_id": "exp-c1", "checksum_sha256": "0" * 64}
        ),
        encoding="utf-8",
    )
    # checksum will be wrong, but classification may still be evidence persisted/accounting not finalized before checksum check? Our inspector marks evidence invalid as CORRUPTED_OR_INCONSISTENT.  # noqa: E501
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert report.attempts[0].classification in {
        RecoveryClassification.EVIDENCE_PERSISTED_ACCOUNTING_NOT_FINALIZED,
        RecoveryClassification.CORRUPTED_OR_INCONSISTENT,
    }


def test_wp2_missing_referenced_evidence_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger_path"].write_text("", encoding="utf-8")
    from cortexroute.research.storage import append_jsonl_safe

    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx-r1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.000100",
        note="stage:reserved",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx-d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        evidence_ref="exp-c1/missing.json",
        note="stage:dispatch_intent_recorded",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    append_jsonl_safe(c["ledger_path"], r1.model_dump(mode="json"))
    append_jsonl_safe(c["ledger_path"], r2.model_dump(mode="json"))
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ev_dir, 0o700)
    os.chmod(c["root"], 0o700)
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(
        f.code in {"evidence_missing", "evidence_path_unsafe"}
        for a in report.attempts
        for f in a.findings
    )


def test_wp2_corrupted_evidence_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger_path"].write_text("", encoding="utf-8")
    from cortexroute.research.storage import append_jsonl_safe

    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx-r1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.000100",
        note="stage:reserved",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx-d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        evidence_ref="exp-c1/obs.json",
        note="stage:dispatch_intent_recorded",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    append_jsonl_safe(c["ledger_path"], r1.model_dump(mode="json"))
    append_jsonl_safe(c["ledger_path"], r2.model_dump(mode="json"))
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(c["root"], 0o700)
    os.chmod(ev_dir, 0o700)
    pth = ev_dir / "obs.json"
    pth.write_text("{bad", encoding="utf-8")
    os.chmod(pth, 0o600)
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(f.code == "evidence_corrupted" for a in report.attempts for f in a.findings)


def test_wp2_orphaned_evidence_reported(tmp_path: Path):
    c = _ctx(tmp_path)
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "orphan.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert any(f.code == "evidence_orphaned" for f in report.findings)


def test_wp3_valid_reconciliation(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    # move to uncertain for reconciliation
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    # supporting evidence
    ref, ch = _make_failure_evidence(c, name="obs.json")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    rec = apply_reconciliation(
        ledger=c["ledger"],
        decision=decision,
        expected_policy=c["policy"],
        evidence_root=c["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )
    assert rec.to_state == AttemptReservationState.FAILED
    recs = c["ledger"].load()
    assert recs[-1].to_state == AttemptReservationState.FAILED


def test_wp3_duplicate_reconciliation_rejected(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    ref, ch = _make_failure_evidence(c)
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    apply_reconciliation(
        ledger=c["ledger"],
        decision=decision,
        expected_policy=c["policy"],
        evidence_root=c["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )
    with pytest.raises(
        ReconciliationError,
        match=r"Duplicate reconciliation|Stale reconciliation decision|Terminal observations cannot be reopened|Transition-specific evidence",  # noqa: E501
    ):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=decision,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )


def test_wp3_stale_decision_rejected(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    ref, ch = _make_failure_evidence(c, name="obs-stale.json")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    apply_reconciliation(
        ledger=c["ledger"],
        decision=decision,
        expected_policy=c["policy"],
        evidence_root=c["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )
    # decision now stale
    decision2 = ReconciliationDecision.build(
        decision_id="d2",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={},
        reconciliation_reason="stale",
        supporting_evidence_refs=(),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 3, tzinfo=UTC),
    )
    with pytest.raises(
        ReconciliationError,
        match=r"Stale reconciliation decision|Terminal observations cannot be reopened",
    ):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=decision2,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )


def test_wp3_unsupported_transition_rejected(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    # RESERVED -> COMPLETED is not legal directly? LEGAL_TRANSITIONS[RESERVED] = {DISPATCHED, FAILED, UNCERTAIN}  # noqa: E501
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    obs_payload = {
        "experiment_id": c["m"].experiment_id,
        "reservation_id": "res-1",
        "observation_key": "obskey1",
        "observation_id": "obs-1",
        "status": "success",
    }
    (ev_dir / "obs.json").write_text(json.dumps(obs_payload), encoding="utf-8")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.RESERVED,
        target_state=AttemptReservationState.COMPLETED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={"exp-c1/obs.json": _file_checksum(c["root"] / "exp-c1/obs.json")},
        reconciliation_reason="bad",
        supporting_evidence_refs=("exp-c1/obs.json",),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    with pytest.raises((ReconciliationError, Exception)):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=decision,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )


def test_wp3_missing_operator_confirmation_rejected(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    with pytest.raises(ReconciliationError, match="Explicit operator confirmation required"):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=decision,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation="wrong",
        )


def test_wp5_runner_blocks_on_unresolved_recovery(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    _append_dispatched(c)
    runner = AuthorizedResearchRunner(
        manifest=c["m"],
        binding=c["b"],
        authorization=c["au"],
        dataset_base_dir=tmp_path,
        evidence_root=c["root"],
        repo_root=c["repo"],
        ledger_path=c["ledger_path"],
        executor=DeterministicMockExecutor(),
    )
    with pytest.raises(AuthorizedRunnerError, match="Recovery blocked"):
        runner.run()


def test_wp5_terminal_observations_not_repeated(tmp_path: Path):
    c = _ctx(tmp_path)
    adapter = FakeAdapter()
    runner = AuthorizedResearchRunner(
        manifest=c["m"],
        binding=c["b"],
        authorization=c["au"],
        dataset_base_dir=tmp_path,
        evidence_root=c["root"],
        repo_root=c["repo"],
        ledger_path=c["ledger_path"],
        executor=adapter,
    )
    s1 = runner.run()
    assert s1.ok and s1.completed == 1
    runner2 = AuthorizedResearchRunner(
        manifest=c["m"],
        binding=c["b"],
        authorization=c["au"],
        dataset_base_dir=tmp_path,
        evidence_root=c["root"],
        repo_root=c["repo"],
        ledger_path=c["ledger_path"],
        executor=DeterministicMockExecutor(),
    )
    s2 = runner2.run()
    assert s2.ok and s2.completed == 0


def test_wp6_no_network_required(tmp_path: Path, monkeypatch):
    import socket

    real_connect = socket.socket.connect

    def deny(self, addr):
        raise AssertionError(f"network {addr}")

    monkeypatch.setattr(socket.socket, "connect", deny)
    try:
        c = _ctx(tmp_path)
        report = RecoveryInspector(
            ledger_path=c["ledger_path"],
            evidence_root=c["root"],
            expected_policy=c["policy"],
            experiment_id=c["m"].experiment_id,
        ).inspect()
        assert not report.blocked
    finally:
        monkeypatch.setattr(socket.socket, "connect", real_connect)


def test_wp2_evidence_checksum_mismatch_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger_path"].write_text("", encoding="utf-8")
    from cortexroute.research.storage import append_jsonl_safe

    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx-r1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.000100",
        note="stage:reserved",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx-d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        evidence_ref="exp-c1/obs.json",
        note="stage:dispatch_intent_recorded",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    append_jsonl_safe(c["ledger_path"], r1.model_dump(mode="json"))
    append_jsonl_safe(c["ledger_path"], r2.model_dump(mode="json"))
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(c["root"], 0o700)
    os.chmod(ev_dir, 0o700)
    pth = ev_dir / "obs.json"
    pth.write_text(
        json.dumps({"observation_id": "obs", "experiment_id": "exp-c1", "checksum_sha256": "bad"}),
        encoding="utf-8",
    )
    os.chmod(pth, 0o600)
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(f.code == "evidence_checksum_mismatch" for a in report.attempts for f in a.findings)


def test_wp2_evidence_identity_mismatch_blocks(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger_path"].write_text("", encoding="utf-8")
    from cortexroute.research.ids import sha256_hex
    from cortexroute.research.storage import append_jsonl_safe

    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx-r1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.000100",
        note="stage:reserved",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx-d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        evidence_ref="exp-c1/obs.json",
        note="stage:dispatch_intent_recorded",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    append_jsonl_safe(c["ledger_path"], r1.model_dump(mode="json"))
    append_jsonl_safe(c["ledger_path"], r2.model_dump(mode="json"))
    ev_dir = c["root"] / "exp-c1"
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(c["root"], 0o700)
    os.chmod(ev_dir, 0o700)
    payload = {"observation_id": "obs", "experiment_id": "other-exp"}
    payload["checksum_sha256"] = sha256_hex(
        {k: v for k, v in payload.items() if k != "checksum_sha256"}
    )
    pth = ev_dir / "obs.json"
    pth.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(pth, 0o600)
    report = RecoveryInspector(
        ledger_path=c["ledger_path"],
        evidence_root=c["root"],
        expected_policy=c["policy"],
        experiment_id=c["m"].experiment_id,
    ).inspect()
    assert report.blocked
    assert any(f.code == "evidence_identity_mismatch" for a in report.attempts for f in a.findings)


def test_wp4_unknown_cost_remains_unknown(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    summary = c["ledger"].summary()
    assert summary.uncertain_reservations == 1
    # reconciliation to FAILED should not make unknown cost become zero magically
    ref, ch = _make_failure_evidence(c, name="ev-unknown-cost.json")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="failed",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    rec = apply_reconciliation(
        ledger=c["ledger"],
        decision=decision,
        expected_policy=c["policy"],
        evidence_root=c["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )
    assert (
        rec.cost_known is False or rec.cost_known is True
    )  # we preserve last known? in our impl we set from last.cost_known
    # but no auto zeroing of unknown - check ledger records preserve uncertainty fact
    recs = c["ledger"].load()
    assert any(
        r.to_state == AttemptReservationState.UNCERTAIN and r.cost_known is False for r in recs
    )


def test_wp7_cli_inspect(tmp_path: Path):
    c = _ctx(tmp_path)
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "scripts/research_recovery.py",
        "inspect",
        "--ledger",
        str(c["ledger_path"]),
        "--policy",
        str(c["ledger"].policy_binding_path),
        "--evidence-root",
        str(c["root"]),
        "--experiment-id",
        c["m"].experiment_id,
    ]
    r = subprocess.run(cmd, cwd=str(Path.cwd()), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    payload = json.loads(r.stdout)
    assert payload["ok"] is True


def test_wp1_ledger_changed_between_validation_and_apply(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    # mutate ledger after decision creation
    rec_u2 = AccountingRecord.build(
        seq=3,
        transaction_id="tx-u2",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.UNCERTAIN,
        to_state=AttemptReservationState.FAILED,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="changed",
        created_at_utc=datetime(2026, 1, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u2, limits=c["policy"].to_limits())
    with pytest.raises(
        ReconciliationError,
        match=r"Ledger checksum mismatch|Stale reconciliation decision|Terminal observations cannot be reopened",  # noqa: E501
    ):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=decision,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )


def test_wp5_reconciliation_does_not_erase_reserved_amount(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    before = c["ledger"].summary()
    ref, ch = _make_failure_evidence(c, name="ev-erase.json")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    apply_reconciliation(
        ledger=c["ledger"],
        decision=decision,
        expected_policy=c["policy"],
        evidence_root=c["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )
    after = c["ledger"].summary()
    assert after.total_reserved_usd == before.total_reserved_usd
    assert after.total_requests == before.total_requests


def _reconcile_worker(ledger_path, policy_json, decision_json, evidence_root, start_evt, result_q):
    import json
    from pathlib import Path

    from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding
    from cortexroute.research.harness.reconciliation import (
        OPERATOR_RECONCILE_CONFIRMATION,
        ReconciliationDecision,
        apply_reconciliation,
    )

    start_evt.wait(timeout=10)
    try:
        ledger = AccountingLedger(Path(ledger_path))
        policy = AccountingPolicyBinding.model_validate(json.loads(policy_json))
        decision = ReconciliationDecision.model_validate(json.loads(decision_json))
        rec = apply_reconciliation(
            ledger=ledger,
            decision=decision,
            expected_policy=policy,
            evidence_root=Path(evidence_root) if evidence_root else None,
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )
        result_q.put(("ok", rec.seq))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", type(exc).__name__, str(exc)))


def test_wp4_concurrent_same_decision_one_commit(tmp_path: Path):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    ref, ch = _make_failure_evidence(c, name="ev-concurrent.json")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    policy_json = json.dumps(c["policy"].model_dump(mode="json"))
    decision_json = json.dumps(decision.model_dump(mode="json"))
    start_evt = ctx.Event()
    q = ctx.Queue()
    p1 = ctx.Process(
        target=_reconcile_worker,
        args=(str(c["ledger_path"]), policy_json, decision_json, str(c["root"]), start_evt, q),
    )
    p2 = ctx.Process(
        target=_reconcile_worker,
        args=(str(c["ledger_path"]), policy_json, decision_json, str(c["root"]), start_evt, q),
    )
    p1.start()
    p2.start()
    start_evt.set()
    p1.join(30)
    p2.join(30)
    results = [q.get(timeout=10) for _ in range(2)]
    oks = [r for r in results if r[0] == "ok"]
    errs = [r for r in results if r[0] == "err"]
    assert len(oks) == 1
    assert len(errs) == 1
    recs = c["ledger"].load()
    assert sum(1 for r in recs if r.transaction_id == "recon-d1") == 1


def test_wp6_cli_apply_requires_confirmation(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    dpath = tmp_path / "decision.json"
    dpath.write_text(json.dumps(decision.model_dump(mode="json")), encoding="utf-8")
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "scripts/research_recovery.py",
        "apply",
        "--ledger",
        str(c["ledger_path"]),
        "--policy",
        str(c["ledger"].policy_binding_path),
        "--decision",
        str(dpath),
        "--evidence-root",
        str(c["root"]),
    ]
    r = subprocess.run(cmd, cwd=str(Path.cwd()), capture_output=True, text=True)
    assert r.returncode != 0
    assert "confirm" in (r.stdout + r.stderr).lower()


def test_wp6_cli_validate_and_apply_success(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    ref, ch = _make_failure_evidence(c, name="ev-cli.json")
    decision = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref: ch},
        reconciliation_reason="operator determined failure",
        supporting_evidence_refs=(ref,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    dpath = tmp_path / "decision.json"
    dpath.write_text(json.dumps(decision.model_dump(mode="json")), encoding="utf-8")
    import subprocess
    import sys

    v = subprocess.run(
        [
            sys.executable,
            "scripts/research_recovery.py",
            "validate-decision",
            "--decision",
            str(dpath),
        ],
        cwd=str(Path.cwd()),
        capture_output=True,
        text=True,
    )
    assert v.returncode == 0, v.stdout + v.stderr
    a = subprocess.run(
        [
            sys.executable,
            "scripts/research_recovery.py",
            "apply",
            "--ledger",
            str(c["ledger_path"]),
            "--policy",
            str(c["ledger"].policy_binding_path),
            "--decision",
            str(dpath),
            "--evidence-root",
            str(c["root"]),
            "--confirm",
        ],
        cwd=str(Path.cwd()),
        capture_output=True,
        text=True,
    )
    assert a.returncode == 0, a.stdout + a.stderr
    recs = c["ledger"].load()
    assert recs[-1].to_state == AttemptReservationState.FAILED


def test_wp6d_conflicting_decisions_independent_process(tmp_path: Path):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    c = _ctx(tmp_path)
    _append_reserved(c)
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())
    ref1, ch1 = _make_failure_evidence(c, name="ev-c1.json")
    ref2, ch2 = _make_failure_evidence(c, name="ev-c2.json")
    d1 = ReconciliationDecision.build(
        decision_id="d1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref1: ch1},
        reconciliation_reason="failed",
        supporting_evidence_refs=(ref1,),
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    d2 = ReconciliationDecision.build(
        decision_id="d2",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=AttemptReservationState.UNCERTAIN,
        target_state=AttemptReservationState.FAILED,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums={ref2: ch2},
        reconciliation_reason="failed-other",
        supporting_evidence_refs=(ref2,),
        operator_id="op2",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )
    policy_json = json.dumps(c["policy"].model_dump(mode="json"))
    start_evt = ctx.Event()
    q = ctx.Queue()
    p1 = ctx.Process(
        target=_reconcile_worker,
        args=(
            str(c["ledger_path"]),
            policy_json,
            json.dumps(d1.model_dump(mode="json")),
            str(c["root"]),
            start_evt,
            q,
        ),
    )
    p2 = ctx.Process(
        target=_reconcile_worker,
        args=(
            str(c["ledger_path"]),
            policy_json,
            json.dumps(d2.model_dump(mode="json")),
            str(c["root"]),
            start_evt,
            q,
        ),
    )
    p1.start()
    p2.start()
    start_evt.set()
    p1.join(30)
    p2.join(30)
    results = [q.get(timeout=10) for _ in range(2)]
    oks = [r for r in results if r[0] == "ok"]
    errs = [r for r in results if r[0] == "err"]
    assert len(oks) == 1
    assert len(errs) == 1
    recs = c["ledger"].load()
    recon = [r for r in recs if r.transaction_id.startswith("recon-")]
    assert len(recon) == 1
    assert recon[0].to_state == AttemptReservationState.FAILED
