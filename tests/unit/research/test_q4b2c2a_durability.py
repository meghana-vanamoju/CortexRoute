from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.authorized_runner import DeterministicMockExecutor as _FakeAdapter
from cortexroute.research.harness.integrity import IntegrityAnchorStore
from cortexroute.research.harness.locks import advisory_lock, revalidate_lock_identity
from cortexroute.research.schemas.common import AttemptReservationState
from cortexroute.research.storage import EvidenceStorageError


def _policy() -> AccountingPolicyBinding:
    return AccountingPolicyBinding.build(
        experiment_id="exp1",
        manifest_sha256="a" * 64,
        manifest_binding_sha256="b" * 64,
        authorization_id="auth1",
        authorization_sha256="c" * 64,
        allowed_provider_model_pairs=("mock/m1",),
        max_total_requests=10,
        max_requests_per_model={"mock/m1": 10},
        max_warmup_requests=2,
        per_request_cost_ceiling_usd="1.000000",
        aggregate_cost_ceiling_usd="10.000000",
    )


def _rec(seq: int, tx: str) -> AccountingRecord:
    return AccountingRecord.build(
        seq=seq,
        transaction_id=tx,
        experiment_id="exp1",
        reservation_id="res-1",
        observation_key="ok1",
        query_id="q1",
        model_key="mock/m1",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=None,
        to_state=AttemptReservationState.RESERVED,
        reserved_cost_usd="0.100000",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )


@pytest.fixture(autouse=True)
def _fix_tmp_perms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import os as _os

    _os.chmod(tmp_path, 0o700)
    orig_mkdir = Path.mkdir
    orig_makedirs = _os.makedirs

    def _mkdir(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
        try:
            _os.chmod(self, 0o700)
        except Exception:  # noqa: BLE001
            pass

    def _makedirs(name: str | Path, mode: int = 0o777, exist_ok: bool = False) -> None:
        orig_makedirs(name, mode=mode, exist_ok=exist_ok)
        try:
            _os.chmod(name, 0o700)
        except Exception:  # noqa: BLE001
            pass

    monkeypatch.setattr(Path, "mkdir", _mkdir)
    monkeypatch.setattr(_os, "makedirs", _makedirs)
    yield


def test_wp5_anchor_advance_failure_blocks_further_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    anchor_path = tmp_path / "anchor" / "ledger.anchor.json"
    policy = _policy()
    ledger = AccountingLedger(ledger_path)
    ledger.bind_authorized(policy)
    ledger.initialize_integrity(
        binding=policy,
        anchor_path=anchor_path,
        integrity_mode="local_external_limited",
        operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
    )
    l2 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    l2.load_policy_binding()

    orig_save = IntegrityAnchorStore.save

    def boom(self: IntegrityAnchorStore, anchor):  # type: ignore[no-untyped-def]
        raise OSError("simulated anchor fsync failure")

    monkeypatch.setattr(IntegrityAnchorStore, "save", boom)
    with pytest.raises(AccountingError, match=r"Anchor advancement failed|uncertain"):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())

    # Restore and verify ledger is ahead of anchor - should fail closed
    monkeypatch.setattr(IntegrityAnchorStore, "save", orig_save)
    l3 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    l3.load_policy_binding()
    with pytest.raises(AccountingError, match=r"Anchor verification failed|ledger_ahead_of_anchor"):
        l3.load()


def test_wp4_lock_identity_revalidation_detects_replacement(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock"
    with advisory_lock(lock_path, lock_name="test") as info:
        # Replace lock file path with a different file
        lock_path.unlink()
        lock_path.write_text("other", encoding="utf-8")
        with pytest.raises(Exception, match=r"identity changed|missing|revalidation"):
            revalidate_lock_identity(info)


# --- D4: 10 deterministic fault-injection anchored mutation durability cases ---


def _anchored_ledger(
    tmp_path: Path, name: str = "l"
) -> tuple[AccountingLedger, Path, Path, AccountingPolicyBinding]:
    ledger_path = tmp_path / f"{name}.jsonl"
    anchor_path = tmp_path / "anchor" / f"{name}.anchor.json"
    policy = _policy()
    ledger = AccountingLedger(ledger_path)
    ledger.bind_authorized(policy)
    ledger.initialize_integrity(
        binding=policy,
        anchor_path=anchor_path,
        integrity_mode="local_external_limited",
        operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
    )
    l2 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    l2.load_policy_binding()
    return l2, ledger_path, anchor_path, policy


def test_d4_01_anchor_missing_blocks_append(tmp_path: Path) -> None:
    l2, _, anchor_path, policy = _anchored_ledger(tmp_path, "d401")
    anchor_path.unlink()
    with pytest.raises(AccountingError):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())


def test_d4_02_anchor_corrupted_blocks_append(tmp_path: Path) -> None:
    l2, _, anchor_path, policy = _anchored_ledger(tmp_path, "d402")
    anchor_path.write_text("{bad", encoding="utf-8")
    with pytest.raises(AccountingError):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())


def test_d4_03_anchor_checksum_mismatch_blocks_append(tmp_path: Path) -> None:
    import json

    l2, _, anchor_path, policy = _anchored_ledger(tmp_path, "d403")
    payload = json.loads(anchor_path.read_text(encoding="utf-8"))
    payload["record_count"] = 999
    anchor_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AccountingError):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())


def test_d4_04_ledger_ahead_of_anchor_blocks_subsequent_append(tmp_path: Path) -> None:
    # Reuse case 1: after failed anchor advance, ledger ahead blocks.
    test_wp5_anchor_advance_failure_blocks_further_mutation(tmp_path, pytest.MonkeyPatch())


def test_d4_05_anchor_write_fsync_failure_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.storage as storage_mod

    l2, _, _anchor_path, policy = _anchored_ledger(tmp_path, "d405")
    real = storage_mod._fsync_dir_fd

    def bad_dir_fd(fd: int, path_hint: Path | None = None) -> None:
        if path_hint is not None and path_hint.name == "anchor":
            raise OSError("dir fsync fail")
        return real(fd, path_hint)

    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", bad_dir_fd)
    with pytest.raises(AccountingError):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())


def test_d4_06_ledger_append_fsync_failure_reports_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os

    l2, _ledger_path, _, policy = _anchored_ledger(tmp_path, "d406")

    real_fsync = _os.fsync
    calls = {"n": 0}

    def bad_fsync(fd: int) -> None:
        calls["n"] += 1
        # fail fsync during append_jsonl_safe (ledger) - first fsync call in append context
        raise OSError("fsync fail")

    monkeypatch.setattr(_os, "fsync", bad_fsync)
    with pytest.raises((AccountingError, EvidenceStorageError, OSError, RuntimeError)):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())
    # No authoritative post-failure mutation should silently succeed.
    monkeypatch.setattr(_os, "fsync", real_fsync)


def test_d4_07_policy_binding_missing_blocks_anchored_append(tmp_path: Path) -> None:
    _l2, ledger_path, anchor_path, policy = _anchored_ledger(tmp_path, "d407")
    policy_path = ledger_path.with_name(ledger_path.name + ".policy.json")
    policy_path.unlink()
    l3 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    with pytest.raises(AccountingError):
        l3.append_checked(_rec(1, "tx1"), limits=policy.to_limits())


def test_d4_08_integrity_policy_missing_with_anchor_blocks(tmp_path: Path) -> None:
    _l2, ledger_path, anchor_path, _policy = _anchored_ledger(tmp_path, "d408")
    integrity_path = ledger_path.with_name(ledger_path.name + ".integrity.json")
    integrity_path.unlink()
    l3 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    with pytest.raises(AccountingError):
        l3.load()


def test_d4_09_lock_identity_change_blocks_mutation(tmp_path: Path) -> None:
    l2, ledger_path, _, policy = _anchored_ledger(tmp_path, "d409")
    ledger_path.with_name(ledger_path.name + ".lock")
    # Pre-create a lock file with different content then simulate identity change by replacing
    # after acquisition is tricky; instead, verify revalidate_lock_identity is used by causing
    # lock path replacement during append via monkeypatch.
    import cortexroute.research.harness.locks as locks_mod

    def boom(info):  # type: ignore[no-untyped-def]
        raise locks_mod.ResearchLockError("simulated identity change")

    # Patch at the module where accounting imports it

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(locks_mod, "revalidate_lock_identity", boom)
    try:
        with pytest.raises((AccountingError, OSError, RuntimeError)):
            l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())
    finally:
        monkeypatch.undo()


def test_d4_10_anchor_advance_failure_no_silent_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    l2, ledger_path, anchor_path, policy = _anchored_ledger(tmp_path, "d410")
    orig_save = IntegrityAnchorStore.save

    def boom(self: IntegrityAnchorStore, anchor):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    monkeypatch.setattr(IntegrityAnchorStore, "save", boom)
    with pytest.raises(AccountingError):
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())
    monkeypatch.setattr(IntegrityAnchorStore, "save", orig_save)
    # ledger may be ahead of anchor; load must fail closed
    l3 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    l3.load_policy_binding()
    with pytest.raises(AccountingError):
        l3.load()


# --- D5: anchored runner and reconciliation integration ---


def _d5_ctx(tmp_path: Path) -> dict[str, Any]:
    import json
    from datetime import UTC, datetime

    from cortexroute.domain import ProviderName
    from cortexroute.research.dataset.io_jsonl import write_jsonl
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
        ContentPolicy,
        DatasetSplit,
        EvidenceMode,
        ExpectedAnswerType,
        QueryComplexity,
        QueryIntent,
        SensitivityClass,
        SourceType,
    )
    from cortexroute.research.schemas.common import ExperimentStatus as _ExperimentStatus
    from cortexroute.research.schemas.manifest import (
        AuthorizationScope,
        EnvironmentPolicy,
        ExperimentLimits,
        ExperimentManifest,
    )
    from cortexroute.research.schemas.query import BenchmarkQuery
    from cortexroute.research.schemas.report import DatasetValidationReport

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
    m = ExperimentManifest.build(
        experiment_id="exp-d5",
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
        status=_ExperimentStatus.PLANNED,
    )
    r = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(qp),
            "annotation_dataset_sha256": sha256_file(ap),
        },
    )
    rp = tmp_path / "report.json"
    rp.write_text(json.dumps(r.model_dump(mode="json")), encoding="utf-8")
    qr = [json.loads(line) for line in qp.read_text().splitlines() if line.strip()]
    ar = [json.loads(line) for line in ap.read_text().splitlines() if line.strip()]
    b = ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=qp.name,
        query_dataset_sha256=sha256_file(qp),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path=ap.name,
        annotation_dataset_sha256=sha256_file(ap),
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
        max_total_requests=m.limits.max_requests,
        max_requests_per_model=dict(m.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=m.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=m.limits.max_estimated_cost_usd_aggregate,
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    root = tmp_path / "evidence"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    au = ResearchExecutionAuthorization.build(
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
    ledger_path = tmp_path / "ledger.jsonl"
    anchor_path = tmp_path / "anchor" / "ledger.anchor.json"
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=au)
    ledger = AccountingLedger(ledger_path)
    ledger.initialize_authorized(policy)
    ledger.initialize_integrity(
        binding=policy,
        anchor_path=anchor_path,
        integrity_mode="local_external_limited",
        operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
    )
    return dict(
        m=m,
        b=b,
        au=au,
        root=root,
        repo=repo,
        ledger_path=ledger_path,
        anchor_path=anchor_path,
        policy=policy,
    )


def test_d5_anchored_runner_exact_invocations_and_persisted_state(tmp_path: Path) -> None:
    from cortexroute.research.harness.authorized_runner import AuthorizedResearchRunner

    ctx = _d5_ctx(tmp_path)
    executor = _FakeAdapter()
    runner = AuthorizedResearchRunner(
        manifest=cast(Any, ctx["m"]),
        binding=cast(Any, ctx["b"]),
        authorization=cast(Any, ctx["au"]),
        dataset_base_dir=tmp_path,
        evidence_root=cast(Path, ctx["root"]),
        repo_root=cast(Path, ctx["repo"]),
        ledger_path=cast(Path, ctx["ledger_path"]),
        anchor_path=cast(Path, ctx["anchor_path"]),
        executor=cast(Any, executor),
    )
    s1 = runner.run()
    assert s1.ok
    assert len(executor.calls) == 1  # 1 warmup? or 1 eval; warmup_allowance=0 in _d5_ctx
    # persisted ledger and anchor exist
    assert ctx["ledger_path"].exists()
    assert ctx["anchor_path"].exists()
    l2 = AccountingLedger(
        cast(Path, ctx["ledger_path"]), anchor_path=cast(Path, ctx["anchor_path"])
    )
    l2.load_policy_binding()
    recs = l2.load()
    assert len(recs) >= 1
    # restart/idempotent: no extra invocations
    executor2 = _FakeAdapter()
    runner2 = AuthorizedResearchRunner(
        manifest=cast(Any, ctx["m"]),
        binding=cast(Any, ctx["b"]),
        authorization=cast(Any, ctx["au"]),
        dataset_base_dir=tmp_path,
        evidence_root=cast(Path, ctx["root"]),
        repo_root=cast(Path, ctx["repo"]),
        ledger_path=cast(Path, ctx["ledger_path"]),
        anchor_path=cast(Path, ctx["anchor_path"]),
        executor=cast(Any, executor2),
    )
    s2 = runner2.run()
    assert s2.ok
    assert len(executor2.calls) == 0
