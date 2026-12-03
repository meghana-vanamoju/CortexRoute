import multiprocessing as mp
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingLimits,
    AccountingRecord,
)
from cortexroute.research.schemas.common import AttemptReservationState

spawn = mp.get_context("spawn")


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
        reservation_id=f"res-{seq}-{tx}",
        observation_key=obs,
        query_id="q1",
        model_key=kw.pop("model_key", "ollama/llama3.2:latest"),
        repetition=1,
        is_warmup=kw.pop("is_warmup", False),
        is_evaluation=kw.pop("is_evaluation", True),
        from_state=from_state,
        to_state=to_state,
        reserved_cost_usd=kw.pop("reserved_cost_usd", "0.010000"),
        committed_estimated_cost_usd=kw.pop("committed_estimated_cost_usd", "0.000000"),
        cost_known=kw.pop("cost_known", True),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return AccountingRecord.build(**base)


def _reserve_worker(
    ledger_path: str,
    tx: str,
    obs: str,
    limits_dict: dict[str, Any],
    q: Any,
    barrier: Any,
    *,
    model_key: str = "ollama/llama3.2:latest",
    is_warmup: bool = False,
    reserved_cost_usd: str = "0.010000",
) -> None:
    from datetime import UTC, datetime
    from decimal import Decimal
    from pathlib import Path

    from cortexroute.research.harness.accounting import (
        AccountingLedger,
        AccountingLimits,
        AccountingRecord,
    )
    from cortexroute.research.schemas.common import AttemptReservationState

    barrier.wait(timeout=15)
    limits = AccountingLimits(
        max_total_requests=limits_dict["max_total_requests"],
        max_requests_per_model=limits_dict["max_requests_per_model"],
        per_request_cost_ceiling_usd=Decimal(limits_dict["per_request_cost_ceiling_usd"]),
        aggregate_cost_ceiling_usd=Decimal(limits_dict["aggregate_cost_ceiling_usd"]),
        max_warmup_requests=limits_dict.get("max_warmup_requests", 0),
    )
    last_err: Exception | None = None
    for seq in range(1, 20):
        rec = AccountingRecord.build(
            seq=seq,
            transaction_id=tx,
            experiment_id="exp1",
            reservation_id=f"res-{seq}-{tx}",
            observation_key=obs,
            query_id="q1",
            model_key=model_key,
            repetition=1,
            is_warmup=is_warmup,
            is_evaluation=not is_warmup,
            from_state=None,
            to_state=AttemptReservationState.RESERVED,
            reserved_cost_usd=reserved_cost_usd,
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


def test_wp2_concurrent_final_aggregate_budget(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="0.010000",
    )
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx1", "obs1", limits, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx2", "obs2", limits, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    recs = AccountingLedger(ledger_path).load()
    summary = AccountingLedger(ledger_path).summary(recs)
    assert summary.total_requests == 1
    assert Decimal(summary.total_reserved_usd) <= Decimal("0.010000")


def test_wp2_concurrent_final_total_request_allowance(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="10.00",
    )
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx1", "obs1", limits, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx2", "obs2", limits, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    summary = AccountingLedger(ledger_path).summary()
    assert summary.total_requests == 1


def test_wp2_concurrent_final_per_model_request_allowance(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="10.00",
    )
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx1", "obs1", limits, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx2", "obs2", limits, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    summary = AccountingLedger(ledger_path).summary()
    assert summary.per_model_requests.get("ollama/llama3.2:latest", 0) == 1


def test_wp2_concurrent_final_warmup_allowance(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="10.00",
        max_warmup_requests=1,
    )
    p1 = spawn.Process(
        target=_reserve_worker,
        args=(str(ledger_path), "tx1", "obs1", limits, q, barrier),
        kwargs={"is_warmup": True, "reserved_cost_usd": "0.000000"},
    )
    p2 = spawn.Process(
        target=_reserve_worker,
        args=(str(ledger_path), "tx2", "obs2", limits, q, barrier),
        kwargs={"is_warmup": True, "reserved_cost_usd": "0.000000"},
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    summary = AccountingLedger(ledger_path).summary()
    assert summary.warmup_requests == 1


def test_wp2_concurrent_same_observation_key(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="10.00",
    )
    # same obs key, different tx
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx1", "same-obs", limits, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx2", "same-obs", limits, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    recs = AccountingLedger(ledger_path).load()
    obs_keys = [r.observation_key for r in recs if r.from_state is None]
    assert obs_keys.count("same-obs") == 1


def test_wp2_concurrent_duplicate_transaction_ids(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="10.00",
    )
    # same tx id, different obs keys
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "dup-tx", "obs1", limits, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "dup-tx", "obs2", limits, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    recs = AccountingLedger(ledger_path).load()
    txs = [r.transaction_id for r in recs]
    assert txs.count("dup-tx") == 1


def _transition_worker(
    ledger_path: str, tx: str, obs: str, from_state: str, to_state: str, q: Any, barrier: Any
) -> None:
    from datetime import UTC, datetime
    from decimal import Decimal
    from pathlib import Path

    from cortexroute.research.harness.accounting import (
        AccountingLedger,
        AccountingLimits,
        AccountingRecord,
    )
    from cortexroute.research.schemas.common import AttemptReservationState

    barrier.wait(timeout=15)
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )
    fs = AttemptReservationState(from_state)
    ts = AttemptReservationState(to_state)
    last_err: Exception | None = None
    for seq in range(2, 20):
        rec = AccountingRecord.build(
            seq=seq,
            transaction_id=tx,
            experiment_id="exp1",
            reservation_id="res-1-tx1",
            observation_key=obs,
            query_id="q1",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            is_warmup=False,
            is_evaluation=True,
            from_state=fs,
            to_state=ts,
            reserved_cost_usd="0.000000",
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


def test_wp2_concurrent_modify_existing_reservation(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )
    AccountingLedger(ledger_path).append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    p1 = spawn.Process(
        target=_transition_worker,
        args=(str(ledger_path), "tx2", "obs1", "reserved", "dispatched", q, barrier),
    )
    p2 = spawn.Process(
        target=_transition_worker,
        args=(str(ledger_path), "tx3", "obs1", "reserved", "dispatched", q, barrier),
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 1
    recs = AccountingLedger(ledger_path).load()
    dispatched = [r for r in recs if r.to_state == AttemptReservationState.DISPATCHED]
    assert len(dispatched) == 1


def test_wp2_restart_reconstruction_after_concurrent_reservations(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    q: Any = spawn.Queue()
    barrier: Any = spawn.Barrier(2)
    limits = dict(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="10.00",
    )
    p1 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx1", "obs1", limits, q, barrier)
    )
    p2 = spawn.Process(
        target=_reserve_worker, args=(str(ledger_path), "tx2", "obs2", limits, q, barrier)
    )
    p1.start()
    p2.start()
    p1.join(20)
    p2.join(20)
    results = [q.get(timeout=5), q.get(timeout=5)]
    assert results.count("ok") == 2
    summary1 = AccountingLedger(ledger_path).summary()
    # restart
    summary2 = AccountingLedger(ledger_path).summary()
    assert summary2.total_requests == 2
    assert summary2.total_reserved_usd == summary1.total_reserved_usd
