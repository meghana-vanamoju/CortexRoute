import multiprocessing as mp
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingLimits,
    AccountingRecord,
)
from cortexroute.research.schemas.common import AttemptReservationState

spawn = mp.get_context("spawn")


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


def test_wp1_failure_before_append_preserves_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.harness.accounting as acc_mod

    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    limits = _limits()
    real = acc_mod.append_jsonl_safe  # type: ignore[attr-defined]

    def fail_before(path: Path, payload: dict[str, Any], *, file_mode: int = 0o600) -> None:
        raise OSError("injected before append")

    monkeypatch.setattr(acc_mod, "append_jsonl_safe", fail_before)
    with pytest.raises(OSError):
        ledger.append_checked(
            _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
        )
    monkeypatch.setattr(acc_mod, "append_jsonl_safe", real)
    assert (
        not (tmp_path / "ledger.jsonl").exists()
        or (tmp_path / "ledger.jsonl").read_text(encoding="utf-8") == ""
    )
    # ledger remains usable and can accept a fresh reservation
    ledger2 = AccountingLedger(tmp_path / "ledger.jsonl")
    ledger2.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    assert ledger2.summary().total_requests == 1


def test_wp1_partial_jsonl_append_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = AccountingLedger(path)
    limits = _limits()
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    # simulate partial final record
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq":2,"transaction_id"')
        f.flush()
        os.fsync(f.fileno())
    with pytest.raises(AccountingError, match="Corrupted ledger"):
        AccountingLedger(path).load()
    # further reservations must be blocked because durable state cannot be established
    with pytest.raises(AccountingError):
        AccountingLedger(path).append_checked(
            _rec(2, "tx2", "obs2", None, AttemptReservationState.RESERVED), limits=limits
        )


def test_wp1_enospc_during_append_blocks_further_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    limits = _limits()
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )

    real_fdopen = os.fdopen

    class BadFile:
        def __init__(self, f: Any) -> None:
            self._f = f

        def write(self, data: Any) -> int:
            raise OSError(28, "No space left on device")

        def flush(self) -> Any:
            return self._f.flush()

        def fileno(self) -> int:
            return int(self._f.fileno())

        def __enter__(self) -> "BadFile":
            self._f.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._f.__exit__(exc_type, exc, tb)

    def bad_fdopen(fd: int, mode: str, *args: Any, **kwargs: Any) -> Any:
        f = real_fdopen(fd, mode, *args, **kwargs)
        return BadFile(f)

    monkeypatch.setattr(os, "fdopen", bad_fdopen)
    with pytest.raises(Exception):  # noqa: B017
        ledger.append_checked(
            _rec(2, "tx2", "obs2", None, AttemptReservationState.RESERVED), limits=limits
        )
    # first record intact
    recs = AccountingLedger(tmp_path / "ledger.jsonl").load()
    assert len(recs) == 1
    assert recs[0].transaction_id == "tx1"


def test_wp1_file_fsync_failure_reports_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    limits = _limits()
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )

    def bad_fsync(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", bad_fsync)
    with pytest.raises(Exception, match=r"durability uncertain|fsync failed"):
        ledger.append_checked(
            _rec(2, "tx2", "obs2", None, AttemptReservationState.RESERVED), limits=limits
        )
    # State is uncertain - do not blindly retry same tx as if nothing happened.
    # Ledger may be loadable or may contain partial/corrupted line; both must be handled safely.
    path = tmp_path / "ledger.jsonl"
    try:
        recs = AccountingLedger(path).load()
        txs = [r.transaction_id for r in recs]
        assert "tx1" in txs
        # if tx2 persisted, it must not be duplicated by naive retry
        if "tx2" in txs:
            with pytest.raises(AccountingError):
                AccountingLedger(path).append_checked(
                    _rec(3, "tx2", "obs2", None, AttemptReservationState.RESERVED), limits=limits
                )
    except AccountingError:
        # Corrupted/uncertain ledger must fail closed
        with pytest.raises(AccountingError):
            AccountingLedger(path).load()


def test_wp1_dir_fsync_failure_reports_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.storage as storage_mod

    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    limits = _limits()

    def bad_dir_fsync(path: Path) -> None:
        raise OSError("dir fsync failed")

    def bad_dir_fsync_fd(fd: int, path_hint: Path | None = None) -> None:
        raise OSError("dir fsync failed")

    monkeypatch.setattr(storage_mod, "_fsync_dir", bad_dir_fsync)
    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", bad_dir_fsync_fd)
    with pytest.raises(Exception, match="durability uncertain"):
        ledger.append_checked(
            _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
        )
    # record may be present (written+file fsynced before dir fsync)
    recs = AccountingLedger(tmp_path / "ledger.jsonl").load()
    assert len(recs) >= 1
    assert recs[0].transaction_id == "tx1"


def test_wp1_append_then_ack_failure_does_not_allow_duplicate_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.harness.accounting as acc_mod

    ledger_path = tmp_path / "ledger.jsonl"
    limits = _limits()
    real = acc_mod.append_jsonl_safe  # type: ignore[attr-defined]

    def append_then_fail(path: Path, payload: dict[str, Any], *, file_mode: int = 0o600) -> None:
        real(path, payload, file_mode=file_mode)
        raise RuntimeError("ack failed after append")

    monkeypatch.setattr(acc_mod, "append_jsonl_safe", append_then_fail)
    with pytest.raises(RuntimeError, match="ack failed"):
        AccountingLedger(ledger_path).append_checked(
            _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
        )
    monkeypatch.setattr(acc_mod, "append_jsonl_safe", real)

    # Record is on disk - must not auto-repeat same transaction
    recs = AccountingLedger(ledger_path).load()
    assert [r.transaction_id for r in recs] == ["tx1"]
    with pytest.raises(AccountingError, match="Duplicate transaction"):
        AccountingLedger(ledger_path).append_checked(
            _rec(2, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
        )
    # Ledger still has exactly one reservation
    assert AccountingLedger(ledger_path).summary().total_requests == 1


def _wp1_crash_after_append_worker(ledger_path: str) -> None:
    import os
    from datetime import UTC, datetime
    from decimal import Decimal
    from pathlib import Path

    import cortexroute.research.harness.accounting as acc_mod
    from cortexroute.research.harness.accounting import (
        AccountingLedger,
        AccountingLimits,
        AccountingRecord,
    )
    from cortexroute.research.schemas.common import AttemptReservationState

    real = acc_mod.append_jsonl_safe  # type: ignore[attr-defined]

    def append_then_crash(path: Path, payload: dict[str, Any], *, file_mode: int = 0o600) -> None:
        real(path, payload, file_mode=file_mode)
        os._exit(99)

    acc_mod.append_jsonl_safe = append_then_crash  # type: ignore[attr-defined]
    limits = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )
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
    AccountingLedger(Path(ledger_path)).append_checked(rec, limits=limits)


def test_wp1_process_termination_after_append_restart_reconstructs(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    p = spawn.Process(target=_wp1_crash_after_append_worker, args=(str(ledger_path),))
    p.start()
    p.join(10)
    assert p.exitcode == 99
    recs = AccountingLedger(ledger_path).load()
    assert [r.transaction_id for r in recs] == ["tx1"]
    summary = AccountingLedger(ledger_path).summary()
    assert summary.total_requests == 1
    # retrying same tx must not duplicate
    with pytest.raises(AccountingError, match="Duplicate transaction"):
        AccountingLedger(ledger_path).append_checked(
            _rec(2, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=_limits()
        )


def test_wp1_corrupted_derived_checkpoint_does_not_override_ledger(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    limits = _limits()
    ledger = AccountingLedger(ledger_path)
    ledger.append_checked(
        _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
    )
    # Write a bogus derived checkpoint/summary file next to ledger
    (tmp_path / "budget_summary.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "checkpoint.json").write_text('{"total_requests": 999}', encoding="utf-8")
    # Authoritative ledger remains intact
    ledger2 = AccountingLedger(ledger_path)
    summary = ledger2.summary()
    assert summary.total_requests == 1
    assert [r.transaction_id for r in ledger2.load()] == ["tx1"]


def test_wp1_uncertain_dir_fsync_restart_blocks_blind_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.storage as storage_mod

    ledger_path = tmp_path / "ledger.jsonl"
    limits = _limits()
    real_dir_fsync = storage_mod._fsync_dir
    real_dir_fsync_fd = storage_mod._fsync_dir_fd

    def bad_dir_fsync(path: Path) -> None:
        raise OSError("dir fsync failed")

    def bad_dir_fsync_fd(fd: int, path_hint: Path | None = None) -> None:
        raise OSError("dir fsync failed")

    monkeypatch.setattr(storage_mod, "_fsync_dir", bad_dir_fsync)
    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", bad_dir_fsync_fd)
    with pytest.raises(Exception, match="durability uncertain"):
        AccountingLedger(ledger_path).append_checked(
            _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
        )
    monkeypatch.setattr(storage_mod, "_fsync_dir", real_dir_fsync)
    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", real_dir_fsync_fd)

    # After restart, ledger is readable and contains the record - blind retry must be rejected
    recs = AccountingLedger(ledger_path).load()
    assert len(recs) == 1
    with pytest.raises(AccountingError, match="Duplicate"):
        AccountingLedger(ledger_path).append_checked(
            _rec(2, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=limits
        )
