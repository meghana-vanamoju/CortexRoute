import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingLimits,
    AccountingRecord,
)
from cortexroute.research.schemas.common import AttemptReservationState


def _limits() -> AccountingLimits:
    return AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )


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


def test_wp6_duplicate_reservation_id_across_observations_rejected(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    r1 = _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reservation_id="same-res")
    r2 = _rec(2, "tx2", "obs2", None, AttemptReservationState.RESERVED, reservation_id="same-res")
    path.write_text(
        json.dumps(r1.model_dump(mode="json"))
        + "\n"
        + json.dumps(r2.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AccountingError, match="reservation_id"):
        AccountingLedger(path).load()


def test_wp6_empty_new_ledger_is_valid(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "missing.jsonl")
    assert ledger.load() == []
    assert ledger.summary().total_requests == 0


def test_wp6_corrupted_ledger_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text('{"bad":', encoding="utf-8")
    with pytest.raises(AccountingError):
        AccountingLedger(path).load()


def test_wp6_invalid_transition_rejected(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    limits = _limits()
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    with pytest.raises(Exception, match=r"Illegal|State transition mismatch"):
        ledger.append_checked(
            _rec(
                2,
                "tx2",
                "obs1",
                AttemptReservationState.RESERVED,
                AttemptReservationState.COMPLETED,
            ),
            limits=limits,
        )


def test_wp6_seq_gap_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    r1 = _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED)
    r3 = _rec(3, "tx2", "obs2", None, AttemptReservationState.RESERVED)
    path.write_text(
        json.dumps(r1.model_dump(mode="json"))
        + "\n"
        + json.dumps(r3.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AccountingError, match="Non-monotonic or gapped sequence"):
        AccountingLedger(path).load()


def test_wp6_duplicate_seq_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    r1 = _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED)
    r1b = _rec(1, "tx2", "obs2", None, AttemptReservationState.RESERVED)
    path.write_text(
        json.dumps(r1.model_dump(mode="json"))
        + "\n"
        + json.dumps(r1b.model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AccountingError, match="Duplicate sequence number"):
        AccountingLedger(path).load()
