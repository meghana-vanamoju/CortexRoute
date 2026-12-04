from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.integrity import (
    IntegrityAnchorStore,
    LedgerIntegrityAnchor,
)
from cortexroute.research.harness.recovery import RecoveryInspector
from cortexroute.research.schemas.common import AttemptReservationState


def _policy(exp: str = "exp1") -> AccountingPolicyBinding:
    return AccountingPolicyBinding.build(
        experiment_id=exp,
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


def _rec(
    seq: int,
    tx: str,
    obs: str = "ok1",
    *,
    from_state: AttemptReservationState | None = None,
    to_state: AttemptReservationState = AttemptReservationState.RESERVED,
    reserved: str = "0.100000",
    committed: str = "0.000000",
    cost_known: bool = True,
    note: str = "r",
) -> AccountingRecord:
    return AccountingRecord.build(
        seq=seq,
        transaction_id=tx,
        experiment_id="exp1",
        reservation_id="res-1",
        observation_key=obs,
        query_id="q1",
        model_key="mock/m1",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=from_state,
        to_state=to_state,
        reserved_cost_usd=reserved,
        committed_estimated_cost_usd=committed,
        cost_known=cost_known,
        note=note,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _init_anchored(
    tmp_path: Path, *, with_record: bool = False
) -> tuple[Path, Path, AccountingPolicyBinding]:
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
    if with_record:
        l2 = AccountingLedger(ledger_path, anchor_path=anchor_path)
        l2.load_policy_binding()
        l2.append_checked(_rec(1, "tx1"), limits=policy.to_limits())
    return ledger_path, anchor_path, policy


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


def test_wp1_wp2_valid_initialized_empty_ledger(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    recs = ledger.load()
    assert recs == []
    store = IntegrityAnchorStore(anchor_path)
    anchor = store.load()
    assert anchor is not None
    assert anchor.record_count == 0
    assert anchor.last_seq is None


def test_wp1_wp2_valid_non_empty_ledger(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path, with_record=True)
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    recs = ledger.load()
    assert len(recs) == 1
    result = IntegrityAnchorStore(anchor_path).verify(
        experiment_id="exp1",
        policy_binding_checksum=_pol.checksum_sha256,
        ledger_path_ref=str(ledger_path),
        ledger_path=ledger_path,
        records=recs,
    )
    assert result.ok


def test_wp2_missing_required_anchor(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    anchor_path.unlink()
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError, match=r"Anchor verification failed|anchor_missing"):
        ledger.load()


def test_wp2_corrupted_anchor(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    anchor_path.write_text("{bad json", encoding="utf-8")
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError, match=r"Anchor verification failed|Corrupted anchor"):
        ledger.load()


def test_wp2_anchor_checksum_mismatch(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    payload = json.loads(anchor_path.read_text(encoding="utf-8"))
    payload["record_count"] = 999
    anchor_path.write_text(json.dumps(payload), encoding="utf-8")
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError):
        ledger.load()


def test_wp2_wrong_experiment_identity(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    store = IntegrityAnchorStore(anchor_path)
    anchor = store.load()
    assert anchor is not None
    bad = LedgerIntegrityAnchor.build(
        **{
            **anchor.model_dump(mode="json"),
            "checksum_sha256": "0" * 64,
            "experiment_id": "exp-other",
        }
    )
    store.save(bad)
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(
        AccountingError, match=r"anchor_experiment_mismatch|Anchor verification failed"
    ):
        ledger.load()


def test_wp2_wrong_accounting_policy(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    store = IntegrityAnchorStore(anchor_path)
    anchor = store.load()
    assert anchor is not None
    bad = LedgerIntegrityAnchor.build(
        **{
            **anchor.model_dump(mode="json"),
            "checksum_sha256": "0" * 64,
            "policy_binding_checksum": "f" * 64,
        }
    )
    store.save(bad)
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError, match=r"anchor_policy_mismatch|Anchor verification failed"):
        ledger.load()


def test_wp2_wrong_ledger_identity(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    store = IntegrityAnchorStore(anchor_path)
    anchor = store.load()
    assert anchor is not None
    bad = LedgerIntegrityAnchor.build(
        **{
            **anchor.model_dump(mode="json"),
            "checksum_sha256": "0" * 64,
            "ledger_path_ref": "/tmp/other-ledger.jsonl",
        }
    )
    store.save(bad)
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(
        AccountingError, match=r"anchor_ledger_identity_mismatch|Anchor verification failed"
    ):
        ledger.load()


def test_wp2_valid_prefix_suffix_truncation(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path, with_record=True)
    # append second record
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    rec2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx2",
        experiment_id="exp1",
        reservation_id="res-1",
        observation_key="ok1",
        query_id="q1",
        model_key="mock/m1",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    ledger.append_checked(rec2, limits=_pol.to_limits())
    # truncate back to first line
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    ledger_path.write_text(lines[0] + "\n", encoding="utf-8")
    ledger2 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger2.load_policy_binding()
    with pytest.raises(
        AccountingError,
        match=r"Anchor verification failed|suffix_truncation|ledger_ahead|anchor_ahead",
    ):
        ledger2.load()


def test_wp2_complete_ledger_deletion(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path, with_record=True)
    ledger_path.unlink()
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError):
        ledger.load()


def test_wp2_ledger_and_policy_deletion_anchor_survives(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path, with_record=True)
    # remove ledger, policy, and integrity policy - external anchor survives
    ledger_path.unlink()
    policy_path = ledger_path.with_name(ledger_path.name + ".policy.json")
    integrity_path = ledger_path.with_name(ledger_path.name + ".integrity.json")
    if policy_path.exists():
        policy_path.unlink()
    if integrity_path.exists():
        integrity_path.unlink()
    report = RecoveryInspector(
        ledger_path=ledger_path, anchor_path=anchor_path, experiment_id="exp1"
    ).inspect()
    assert report.blocked
    codes = {f.code for f in report.findings}
    assert (
        "ledger_missing_anchor_present" in codes
        or "missing_initialized_ledger" in codes
        or "anchor_inconsistent" in codes
    )


def test_wp2_ledger_ahead_of_anchor(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path, with_record=True)
    # Manually append to ledger without advancing anchor
    rec2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx2",
        experiment_id="exp1",
        reservation_id="res-1",
        observation_key="ok1",
        query_id="q1",
        model_key="mock/m1",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec2.model_dump(mode="json"), sort_keys=True) + "\n")
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError, match=r"ledger_ahead_of_anchor|Anchor verification failed"):
        ledger.load()


def test_wp2_anchor_ahead_of_ledger(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path, with_record=True)
    # Advance anchor by appending properly, then roll back ledger
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    rec2 = AccountingRecord.build(
        seq=2,
        transaction_id="tx2",
        experiment_id="exp1",
        reservation_id="res-1",
        observation_key="ok1",
        query_id="q1",
        model_key="mock/m1",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.DISPATCHED,
        reserved_cost_usd="0.000000",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    ledger.append_checked(rec2, limits=_pol.to_limits())
    # roll back ledger to first record
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    ledger_path.write_text(lines[0] + "\n", encoding="utf-8")
    ledger2 = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger2.load_policy_binding()
    with pytest.raises(
        AccountingError,
        match=r"anchor_ahead_of_ledger|suffix_truncation_suspected|Anchor verification failed",
    ):
        ledger2.load()


def test_wp2_rollback_to_older_ledger_with_surviving_newer_anchor(tmp_path: Path) -> None:
    # same as anchor ahead of ledger - surviving newer anchor detects rollback
    test_wp2_anchor_ahead_of_ledger(tmp_path)


def test_wp2_attempted_integrity_mode_downgrade(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    # Try to load without anchor path - integrity policy exists, should bind anchor from policy
    ledger = AccountingLedger(ledger_path)
    ledger.load_policy_binding()
    # It should have loaded integrity policy and set anchor_path
    assert ledger.integrity_mode != "legacy_unanchored"
    assert ledger.anchor_path == anchor_path


def test_wp2_missing_anchor_followed_by_attempted_reinitialization(tmp_path: Path) -> None:
    ledger_path, anchor_path, _pol = _init_anchored(tmp_path)
    anchor_path.unlink()
    ledger = AccountingLedger(ledger_path, anchor_path=anchor_path)
    ledger.load_policy_binding()
    with pytest.raises(AccountingError, match=r"already exists|cannot be regenerated"):
        ledger.initialize_integrity(
            binding=_pol,
            anchor_path=anchor_path,
            integrity_mode="local_external_limited",
            operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
        )
