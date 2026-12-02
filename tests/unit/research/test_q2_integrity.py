import json
import multiprocessing as mp
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingLimits,
    AccountingRecord,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    ManifestBindingError,
    canonical_jsonl_checksum,
    load_and_validate_bound_inputs,
    sha256_file,
)
from cortexroute.research.ids import record_checksum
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


def _manifest(**kw: Any) -> ExperimentManifest:
    base: dict[str, Any] = dict(
        experiment_id="exp-q2",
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


def _dataset(tmp_path: Path) -> tuple[Path, Path]:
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
    q_path = tmp_path / "q.jsonl"
    a_path = tmp_path / "a.jsonl"
    write_jsonl(q_path, [q.model_dump(mode="json")], overwrite=True)
    write_jsonl(a_path, [a.model_dump(mode="json")], overwrite=True)
    return q_path, a_path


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


# --- Deep immutability / binding ---


def test_binding_deep_immutability_nested_containers(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path)
    with pytest.raises(TypeError):
        b.max_requests_per_model["ollama/llama3.2:latest"] = 999
    with pytest.raises(TypeError):
        b.model_configuration["x"] = 1
    with pytest.raises(TypeError):
        b.duplicate_review_decisions["a"] = "b"


def test_binding_rejects_modified_source_after_binding(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path)
    # modify source file after binding
    q_path.write_text(q_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ManifestBindingError, match="checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_binding_rejects_reuse_with_different_manifest(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path)
    m2 = _manifest(random_seed=43)
    with pytest.raises(ManifestBindingError, match="Manifest checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m2, binding=b, base_dir=tmp_path)


def test_binding_rejects_tampered_report_content(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    report_path = tmp_path / "report.json"
    report = {
        "schema_version": "1.0",
        "report_id": "r1",
        "dataset_version": "pilot-v1",
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "status": "pass",
        "checks": {},
        "counts": {},
        "issues": [],
        "input_checksums": {},
        "checksum_sha256": "0" * 64,
    }
    report["checksum_sha256"] = record_checksum(report)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    b = ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q_path.name,
        query_dataset_sha256=sha256_file(q_path),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(q_records),
        annotation_dataset_path=a_path.name,
        annotation_dataset_sha256=sha256_file(a_path),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(a_records),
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
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    # Tamper report after binding
    tampered = dict(report)
    tampered["status"] = "fail"
    tampered["checksum_sha256"] = record_checksum(tampered)
    report_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ManifestBindingError, match=r"checksum mismatch|not pass"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


# --- Accounting concurrency (spawn) ---


def _reserve_worker(ledger_path: str, tx: str, obs: str, seq: int, q: Any, barrier: Any) -> None:
    from datetime import UTC, datetime
    from decimal import Decimal
    from pathlib import Path

    from cortexroute.research.harness.accounting import (
        AccountingError,
        AccountingLedger,
        AccountingRecord,
    )
    from cortexroute.research.schemas.common import AttemptReservationState

    barrier.wait(timeout=10)
    limits = AccountingLimits(
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd=Decimal("1.00"),
        aggregate_cost_ceiling_usd=Decimal("0.010000"),
    )
    last_err: Exception | None = None
    for attempt_seq in range(seq, seq + 5):
        rec = AccountingRecord.build(
            seq=attempt_seq,
            transaction_id=tx,
            experiment_id="exp1",
            reservation_id=f"res-{attempt_seq}-{tx}",
            observation_key=obs,
            query_id="q1",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            is_warmup=False,
            is_evaluation=True,
            from_state=None,
            to_state=AttemptReservationState.RESERVED,
            reserved_cost_usd="0.010000",
            committed_estimated_cost_usd="0.000000",
            cost_known=True,
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        )
        try:
            AccountingLedger(Path(ledger_path)).append_checked(rec, limits=limits)
            q.put("ok")
            return
        except AccountingError as e:
            last_err = e
            if "Expected seq" in str(e):
                continue
            q.put(type(e).__name__)
            return
        except Exception as e:  # noqa: BLE001
            q.put(type(e).__name__)
            return
    q.put(type(last_err).__name__ if last_err else "unknown")


def test_accounting_concurrent_final_budget_reservation(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx1", "obs1", 1, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx2", "obs2", 1, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(15)
    p2.join(15)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    assert any(r != "ok" for r in results)
    recs = AccountingLedger(ledger_path).load()
    summary = AccountingLedger(ledger_path).summary(recs)
    assert summary.total_requests == 1
    assert Decimal(summary.total_reserved_usd) <= Decimal("0.010000")


# --- Ledger corruption ---


def test_accounting_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text("{bad\n", encoding="utf-8")
    with pytest.raises(AccountingError, match="Corrupted ledger"):
        AccountingLedger(path).load()


def test_accounting_rejects_duplicate_tx_id(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    rec = AccountingRecord.build(
        seq=1,
        transaction_id="tx1",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    path.write_text(
        json.dumps(rec.model_dump(mode="json"))
        + "\n"
        + json.dumps(rec.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AccountingError, match=r"Duplicate sequence|Duplicate transaction"):
        AccountingLedger(path).load()


def test_accounting_rejects_invalid_checksum(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    rec = AccountingRecord.build(
        seq=1,
        transaction_id="tx1",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    payload = rec.model_dump(mode="json")
    payload["checksum_sha256"] = "0" * 64
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(AccountingError, match=r"Invalid ledger record|checksum"):
        AccountingLedger(path).load()


def test_accounting_append_requires_limits_for_reservation(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    rec = AccountingRecord.build(
        seq=1,
        transaction_id="tx1",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    with pytest.raises(AccountingError, match="Limits required"):
        ledger.append(rec)


def test_accounting_rejects_gapped_sequence(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx1",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r3 = AccountingRecord.build(
        seq=3,
        transaction_id="tx3",
        experiment_id="exp1",
        reservation_id="r3",
        observation_key="obs1",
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
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    path.write_text(
        json.dumps(r1.model_dump(mode="json"))
        + "\n"
        + json.dumps(r3.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AccountingError, match="Non-monotonic or gapped sequence"):
        AccountingLedger(path).load()


def test_accounting_rejects_reordered_records(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx1",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx2",
        experiment_id="exp1",
        reservation_id="r2",
        observation_key="obs1",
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
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    path.write_text(
        json.dumps(r2.model_dump(mode="json"))
        + "\n"
        + json.dumps(r1.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        AccountingError, match=r"Non-monotonic or gapped sequence|Duplicate sequence"
    ):
        AccountingLedger(path).load()


def test_accounting_rejects_terminal_state_reopen(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )
    r1 = AccountingRecord.build(
        seq=1,
        transaction_id="tx1",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    r2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx2",
        experiment_id="exp1",
        reservation_id="r1",
        observation_key="obs1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.FAILED,
        reserved_cost_usd="0.000000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    ledger.append_checked(r1, limits=limits)
    ledger.append_checked(r2, limits=limits)
    with pytest.raises(Exception, match=r"Illegal"):
        AccountingRecord.build(
            seq=3,
            transaction_id="tx3",
            experiment_id="exp1",
            reservation_id="r1",
            observation_key="obs1",
            query_id="q1",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            is_warmup=False,
            is_evaluation=True,
            from_state=AttemptReservationState.FAILED,
            to_state=AttemptReservationState.COMPLETED,
            reserved_cost_usd="0.000000",
            committed_estimated_cost_usd="0.000000",
            cost_known=True,
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        )
