from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.integrity import IntegrityAnchorStore
from cortexroute.research.harness.locks import advisory_lock, revalidate_lock_identity
from cortexroute.research.schemas.common import AttemptReservationState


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
