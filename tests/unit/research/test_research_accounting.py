from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingRecord,
)
from cortexroute.research.schemas.common import AttemptReservationState


def _rec(
    seq: int,
    tx: str,
    obs: str,
    from_state: AttemptReservationState | None,
    to_state: AttemptReservationState,
    **kw: object,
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


def test_accounting_append_and_summary(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    ledger.append(_rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED))
    ledger.append(
        _rec(
            2,
            "tx2",
            "obs1",
            AttemptReservationState.RESERVED,
            AttemptReservationState.DISPATCHED,
            reserved_cost_usd="0.000000",
        )
    )
    ledger.append(
        _rec(
            3,
            "tx3",
            "obs1",
            AttemptReservationState.DISPATCHED,
            AttemptReservationState.COMPLETED,
            reserved_cost_usd="0.000000",
            committed_estimated_cost_usd="0.010000",
        )
    )
    summary = ledger.summary()
    assert summary.total_requests == 1
    assert summary.evaluation_requests == 1
    assert summary.per_model_requests["ollama/llama3.2:latest"] == 1
    assert summary.total_committed_estimated_usd == "0.010000"


def test_accounting_rejects_illegal_transition(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    ledger.append(_rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED))
    with pytest.raises(Exception, match="Illegal transition"):
        ledger.append(
            _rec(
                2,
                "tx2",
                "obs1",
                AttemptReservationState.RESERVED,
                AttemptReservationState.COMPLETED,
            )
        )


def test_accounting_rejects_duplicate_tx(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    ledger.append(_rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED))
    with pytest.raises(AccountingError, match="Duplicate"):
        ledger.append(
            _rec(
                2,
                "tx1",
                "obs1",
                AttemptReservationState.RESERVED,
                AttemptReservationState.DISPATCHED,
                reserved_cost_usd="0",
            )
        )


def test_accounting_uncertain_not_released(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    ledger.append(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reserved_cost_usd="0.010000")
    )
    ledger.append(
        _rec(
            2,
            "tx2",
            "obs1",
            AttemptReservationState.RESERVED,
            AttemptReservationState.UNCERTAIN,
            reserved_cost_usd="0.000000",
        )
    )
    summary = ledger.summary()
    assert summary.uncertain_reservations == 1
    assert summary.total_uncertain_usd == "0.010000"


def test_accounting_rejects_unknown_cost_zero(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(Exception, match="Unknown monetary cost"):
        ledger.append(
            _rec(
                1,
                "tx1",
                "obs1",
                None,
                AttemptReservationState.RESERVED,
                cost_known=False,
                reserved_cost_usd="0.000000",
            )
        )


def test_accounting_detects_corrupted_ledger(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(path)
    ledger.append(_rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED))
    path.write_text(path.read_text(encoding="utf-8") + "{bad json}\n", encoding="utf-8")
    with pytest.raises(AccountingError, match="Corrupted ledger"):
        ledger.load()
