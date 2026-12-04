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
        per_request_cost_ceiling_usd=Decimal("1.00"),
        aggregate_cost_ceiling_usd=Decimal("10.00"),
        max_warmup_requests=10,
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


def test_wp4_rejects_negative_and_nonfinite_money() -> None:
    with pytest.raises(Exception):  # noqa: B017
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reserved_cost_usd="-0.01")
    with pytest.raises(Exception):  # noqa: B017
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reserved_cost_usd="NaN")
    with pytest.raises(Exception):  # noqa: B017
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reserved_cost_usd="inf")


def test_wp4_unknown_cost_not_zero() -> None:
    with pytest.raises(Exception, match="Unknown monetary cost"):
        _rec(
            1,
            "tx1",
            "obs1",
            None,
            AttemptReservationState.RESERVED,
            cost_known=False,
            reserved_cost_usd="0.000000",
        )


def test_wp4_actual_billed_cost_requires_evidence() -> None:
    with pytest.raises(Exception, match="evidence_ref"):
        _rec(
            1,
            "tx1",
            "obs1",
            None,
            AttemptReservationState.RESERVED,
            actual_billed_cost_usd="0.01",
            evidence_ref=None,
        )


def test_wp4_per_request_and_aggregate_exhaustion(tmp_path: Path) -> None:
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("0.01"),
        aggregate_cost_ceiling_usd=Decimal("0.01"),
        max_warmup_requests=10,
    )
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    ledger.append_checked(
        _rec(
            1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reserved_cost_usd="0.010000"
        ),
        limits=limits,
    )
    with pytest.raises(
        AccountingError, match=r"Aggregate cost ceiling exceeded|Per-request cost ceiling exceeded"
    ):
        ledger.append_checked(
            _rec(
                2,
                "tx2",
                "obs2",
                None,
                AttemptReservationState.RESERVED,
                reserved_cost_usd="0.010000",
            ),
            limits=limits,
        )


def test_wp4_uncertain_reservation_not_auto_released(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    limits = _limits()
    ledger.append_checked(
        _rec(
            1, "tx1", "obs1", None, AttemptReservationState.RESERVED, reserved_cost_usd="0.010000"
        ),
        limits=limits,
    )
    ledger.append_checked(
        _rec(
            2,
            "tx2",
            "obs1",
            AttemptReservationState.RESERVED,
            AttemptReservationState.UNCERTAIN,
            reserved_cost_usd="0.000000",
        ),
        limits=limits,
    )
    summary = ledger.summary()
    assert summary.uncertain_reservations == 1
    assert Decimal(summary.total_uncertain_usd) >= Decimal("0.010000")


def test_wp4_money_quantized_to_six_decimals() -> None:
    rec = _rec(
        1,
        "tx1",
        "obs1",
        None,
        AttemptReservationState.RESERVED,
        reserved_cost_usd="0.0100001",
    )
    assert Decimal(rec.reserved_cost_usd) == Decimal("0.010000")


def test_wp4_terminal_state_cannot_transition(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    limits = _limits()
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
    with pytest.raises(Exception, match=r"Illegal|terminal|No reservation state"):
        ledger.append_checked(
            _rec(
                4,
                "tx4",
                "obs1",
                AttemptReservationState.COMPLETED,
                AttemptReservationState.FAILED,
                reserved_cost_usd="0.000000",
            ),
            limits=limits,
        )
