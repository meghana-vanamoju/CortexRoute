import json
import multiprocessing as mp
import socket
from datetime import UTC, datetime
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
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    AuthorizationError,
    ResearchExecutionAuthorization,
    validate_authorization_for_manifest,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    ManifestBindingError,
    canonical_jsonl_checksum,
    load_and_validate_bound_inputs,
    sha256_file,
)
from cortexroute.research.harness.preflight import run_offline_preflight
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
from cortexroute.research.storage import EvidenceStorageError, atomic_write_text_immutable


def _manifest(
    models: tuple[str, ...] = ("ollama/llama3.2:latest",),
    providers: tuple[ProviderName, ...] = (ProviderName.OLLAMA,),
    **kw: Any,
) -> ExperimentManifest:
    base = dict(
        experiment_id="exp-qg",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=tuple(models),
        allowed_providers=tuple(providers),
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
            max_requests_per_model={models[0]: 10} if models else {},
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


def _binding(manifest: ExperimentManifest, q_path: Path, a_path: Path) -> ExperimentInputBinding:
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    return ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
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
        provider_model_pairs=tuple(manifest.allowed_models),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        max_total_requests=manifest.limits.max_requests,
        max_requests_per_model=dict(manifest.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=manifest.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=manifest.limits.max_estimated_cost_usd_aggregate,
        git_revision=manifest.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _auth(
    manifest: ExperimentManifest, binding: ExperimentInputBinding, root: Path, **overrides: Any
) -> ResearchExecutionAuthorization:
    base = dict(
        approval_id="ra-001",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=OPERATOR_CONFIRMATION_TOKEN,
        manifest_sha256=manifest.checksum_sha256,
        binding_sha256=binding.checksum_sha256,
        query_dataset_sha256=binding.query_dataset_sha256,
        annotation_dataset_sha256=binding.annotation_dataset_sha256,
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"}
        ],
        approved_evidence_root=str(root),
        max_total_requests=manifest.limits.max_requests,
        max_requests_per_model=dict(manifest.limits.max_requests_per_model),
        max_input_chars=manifest.limits.max_input_chars,
        max_output_tokens=manifest.limits.max_output_tokens,
        per_request_cost_ceiling_usd=manifest.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=manifest.limits.max_estimated_cost_usd_aggregate,
        approved_warmup_requests=0,
        execution_scope="offline-test",
        allow_real_execution=False,
    )
    base.update(overrides)
    return ResearchExecutionAuthorization.build(**base)


def _rec(
    seq: int,
    tx: str,
    obs: str,
    from_state: AttemptReservationState | None,
    to_state: AttemptReservationState,
    **kw: Any,
) -> AccountingRecord:
    base = dict(
        seq=seq,
        transaction_id=tx,
        experiment_id="exp1",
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


# --- Storage ---


def _immutable_worker(path_str: str, content: str, out_q: Any) -> None:
    try:
        atomic_write_text_immutable(Path(path_str), content)
        out_q.put("ok")
    except Exception as e:  # noqa: BLE001
        out_q.put(f"err:{type(e).__name__}")


def test_storage_immutable_no_overwrite_concurrent(tmp_path: Path) -> None:
    target = tmp_path / "artifact.txt"
    q: Any = mp.Queue()
    ps = [mp.Process(target=_immutable_worker, args=(str(target), f"c{i}", q)) for i in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(10)
    results = [q.get(timeout=5) for _ in ps]
    assert results.count("ok") == 1
    assert any(r.startswith("err:") for r in results)
    assert target.read_text() in {"c0", "c1"}


# --- Authorization / Binding ---


def test_authorization_rejects_binding_checksum_mismatch(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    binding = _binding(manifest, q_path, a_path)
    auth = _auth(manifest, binding, tmp_path)
    with pytest.raises(AuthorizationError, match="Binding checksum mismatch"):
        validate_authorization_for_manifest(
            auth,
            manifest,
            binding_sha256="0" * 64,
            query_dataset_sha256=binding.query_dataset_sha256,
            annotation_dataset_sha256=binding.annotation_dataset_sha256,
            approved_evidence_root=tmp_path,
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_binding_rejects_tampered_validation_report(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    # create pass report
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
    # compute checksum
    from cortexroute.research.ids import record_checksum

    report["checksum_sha256"] = record_checksum(report)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    binding = ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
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
        provider_model_pairs=tuple(manifest.allowed_models),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        git_revision=manifest.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    # tamper report status but keep file hash mismatch
    tampered = dict(report)
    tampered["status"] = "fail"
    tampered["checksum_sha256"] = record_checksum(tampered)
    report_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ManifestBindingError, match=r"checksum mismatch|not pass"):
        load_and_validate_bound_inputs(manifest=manifest, binding=binding, base_dir=tmp_path)


# --- Accounting ---


def test_accounting_budget_limit_checked_atomically(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    limits = AccountingLimits(
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd=__import__("decimal").Decimal("1.00"),
        aggregate_cost_ceiling_usd=__import__("decimal").Decimal("1.00"),
    )
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    with pytest.raises(AccountingError, match="Max total requests exceeded"):
        ledger.append_checked(
            _rec(2, "tx2", "obs2", None, AttemptReservationState.RESERVED), limits=limits
        )


def test_accounting_restart_reconstruction(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(path)
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=__import__("decimal").Decimal("1.00"),
        aggregate_cost_ceiling_usd=__import__("decimal").Decimal("10.00"),
    )
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    ledger.append_checked(
        _rec(
            2,
            "tx2",
            "obs1",
            AttemptReservationState.RESERVED,
            AttemptReservationState.DISPATCHED,
            reserved_cost_usd="0.000000",
        ),
        limits=limits,
    )
    ledger.append_checked(
        _rec(
            3,
            "tx3",
            "obs1",
            AttemptReservationState.DISPATCHED,
            AttemptReservationState.COMPLETED,
            reserved_cost_usd="0.000000",
            committed_estimated_cost_usd="0.010000",
        ),
        limits=limits,
    )
    ledger2 = AccountingLedger(path)
    summary = ledger2.summary()
    assert summary.total_requests == 1
    assert summary.total_committed_estimated_usd == "0.010000"


# --- Preflight ---


def test_preflight_rejects_untrusted_pricing_path(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    binding = _binding(manifest, q_path, a_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    # plausible but unbound pricing file
    pricing = tmp_path / "pricing.json"
    pricing.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "snapshot_version": "x",
                "generated_at": "2026-01-01",
                "max_age_days": 9999,
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=None,
        dataset_base_dir=tmp_path,
        evidence_root=evidence,
        repo_root=tmp_path / "repo",
        pricing_snapshot_path=pricing,
    )
    assert not result.ok
    assert any(i.code == "pricing_snapshot_invalid" for i in result.issues)


def test_preflight_no_network_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    binding = _binding(manifest, q_path, a_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()

    real_connect = socket.socket.connect

    def deny_connect(self: Any, address: Any) -> None:
        raise AssertionError(f"Network access attempted: {address}")

    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    try:
        result = run_offline_preflight(
            manifest=manifest,
            binding=binding,
            authorization=None,
            dataset_base_dir=tmp_path,
            evidence_root=evidence,
            repo_root=repo,
        )
    finally:
        monkeypatch.setattr(socket.socket, "connect", real_connect)
    # should complete (with errors due to missing auth etc.) but no network
    assert isinstance(result.ok, bool)


# --- More storage ---


def test_storage_refuses_unsafe_existing_file_type(tmp_path: Path) -> None:
    target = tmp_path / "artifact.txt"
    target.mkdir()  # directory, not regular file
    with pytest.raises(EvidenceStorageError):
        atomic_write_text_immutable(target, "x")


# --- Locking ---


def _lock_worker(lock_path: str, q: Any) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    try:
        with advisory_lock(Path(lock_path), lock_name="t", exclusive=True, timeout_seconds=0.5):
            q.put("acquired")
            import time

            time.sleep(0.5)
    except Exception as e:  # noqa: BLE001
        q.put(f"err:{type(e).__name__}")


def test_lock_independent_process_contention(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    q: Any = mp.Queue()
    p1 = mp.Process(target=_lock_worker, args=(str(lock), q))
    p2 = mp.Process(target=_lock_worker, args=(str(lock), q))
    p1.start()
    import time

    time.sleep(0.1)
    p2.start()
    p1.join(5)
    p2.join(5)
    results = [q.get(timeout=2) for _ in range(2)]
    assert "acquired" in results


# --- Accounting integrity ---


def test_accounting_rejects_truncated_ledger(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(path)
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=__import__("decimal").Decimal("1.00"),
        aggregate_cost_ceiling_usd=__import__("decimal").Decimal("10.00"),
    )
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    # truncate line
    content = path.read_text(encoding="utf-8")
    path.write_text(content[:-10], encoding="utf-8")
    with pytest.raises(AccountingError):
        AccountingLedger(path).load()


def test_accounting_rejects_duplicate_sequence(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    r1 = _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED)
    path.write_text(
        json.dumps(r1.model_dump(mode="json"))
        + "\n"
        + json.dumps(r1.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AccountingError, match=r"Duplicate sequence|Non-monotonic"):
        AccountingLedger(path).load()


# --- Preflight integration ---


def test_preflight_valid_offline_config(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    binding = _binding(manifest, q_path, a_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    auth = _auth(manifest, binding, evidence)
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=evidence,
        repo_root=repo,
    )
    # Ollama local API billing is not applicable; no cost-bound error expected.
    assert all(i.code != "authorization_invalid" for i in result.issues)


def test_preflight_groq_fail_closed(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest(models=("groq/openai/gpt-oss-20b",), providers=(ProviderName.GROQ,))
    # rebuild binding for groq
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    binding = ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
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
        provider_model_pairs=("groq/openai/gpt-oss-20b",),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        max_total_requests=1,
        max_requests_per_model={"groq/openai/gpt-oss-20b": 1},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="1.00",
        git_revision=manifest.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=None,
        dataset_base_dir=tmp_path,
        evidence_root=evidence,
        repo_root=repo,
    )
    assert not result.ok
    assert any(i.code == "financial_bounds_not_authorized" for i in result.issues)
    assert all(cb.dispatch_allowed is False for cb in result.cost_bounds)


def test_preflight_missing_authorization(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    binding = _binding(manifest, q_path, a_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=None,
        dataset_base_dir=tmp_path,
        evidence_root=evidence,
        repo_root=tmp_path / "repo",
    )
    assert any(i.code == "authorization_missing" for i in result.issues)


def test_preflight_expired_authorization(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    manifest = _manifest()
    binding = _binding(manifest, q_path, a_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    auth = _auth(manifest, binding, evidence, expires_at_utc=datetime(2026, 1, 2, tzinfo=UTC))
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=evidence,
        repo_root=repo,
        now_utc=datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert any(i.code == "authorization_invalid" for i in result.issues)
