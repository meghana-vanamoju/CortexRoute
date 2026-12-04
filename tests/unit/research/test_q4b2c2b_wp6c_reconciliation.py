# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.research.harness.accounting import (
    AccountingRecord,
)
from cortexroute.research.harness.reconciliation import (
    OPERATOR_RECONCILE_CONFIRMATION,
    ReconciliationDecision,
    ReconciliationError,
    apply_reconciliation,
)
from cortexroute.research.schemas.common import AttemptReservationState

# reuse ctx from q4b2c1 style
from tests.unit.research.test_q4b2c1_recovery_reconciliation import (
    _append_reserved,
    _ctx,
    _ledger_checksum,
    _make_failure_evidence,
    _make_success_evidence,
)


def _mk_decision(
    c,
    *,
    decision_id="d1",
    target=AttemptReservationState.FAILED,
    expected=AttemptReservationState.UNCERTAIN,
    ref=None,
    ch=None,
    evidence_checksums=None,
    supporting_refs=None,
    reason="failed",
):
    if evidence_checksums is None:
        evidence_checksums = {ref: ch} if ref else {}
    if supporting_refs is None:
        supporting_refs = (ref,) if ref else ()
    return ReconciliationDecision.build(
        decision_id=decision_id,
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        expected_current_state=expected,
        target_state=target,
        accounting_policy_identity=c["policy"].checksum_sha256,
        ledger_path_ref=str(c["ledger_path"]),
        ledger_checksum=_ledger_checksum(c["ledger"]),
        evidence_checksums=evidence_checksums,
        reconciliation_reason=reason,
        supporting_evidence_refs=supporting_refs,
        operator_id="op1",
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        decided_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    )


def _to_uncertain(c):
    rec_u = AccountingRecord.build(
        seq=2,
        transaction_id="tx-u1",
        experiment_id=c["m"].experiment_id,
        reservation_id="res-1",
        observation_key="obskey1",
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=AttemptReservationState.RESERVED,
        to_state=AttemptReservationState.UNCERTAIN,
        reserved_cost_usd="0.000000",
        cost_known=False,
        note="uncertain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    c["ledger"].append_checked(rec_u, limits=c["policy"].to_limits())


def test_wp6c_rejects_contradictory_evidence(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    _to_uncertain(c)
    ref, ch = _make_success_evidence(c, name="ok.json")
    # claim FAILED but evidence shows success
    d = _mk_decision(c, target=AttemptReservationState.FAILED, ref=ref, ch=ch)
    with pytest.raises(ReconciliationError, match=r"Contradictory|does not support"):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=d,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )


def test_wp6c_missing_response_artifact_not_proof_of_non_invocation(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    _to_uncertain(c)
    # evidence that claims no invocation due to missing response artifact - must be rejected
    ev_dir = c["root"] / c["m"].experiment_id
    ev_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(c["root"], 0o700)
    os.chmod(ev_dir, 0o700)
    payload = {
        "experiment_id": c["m"].experiment_id,
        "reservation_id": "res-1",
        "observation_key": "obskey1",
        "observation_id": "obs-1",
        "status": "failure",
        "diagnostic_reason": "missing response artifact proves no invocation",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    p = ev_dir / "bad.json"
    p.write_bytes(raw)
    os.chmod(p, 0o600)
    ref = f"{c['m'].experiment_id}/bad.json"
    ch = hashlib.sha256(raw).hexdigest()
    d = _mk_decision(c, target=AttemptReservationState.FAILED, ref=ref, ch=ch)
    with pytest.raises(
        ReconciliationError, match="Missing response artifact cannot prove non-invocation"
    ):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=d,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )


def test_wp6c_rejects_terminal_reopen(tmp_path: Path):
    c = _ctx(tmp_path)
    _append_reserved(c)
    _to_uncertain(c)
    ref, ch = _make_failure_evidence(c)
    d = _mk_decision(c, target=AttemptReservationState.FAILED, ref=ref, ch=ch)
    apply_reconciliation(
        ledger=c["ledger"],
        decision=d,
        expected_policy=c["policy"],
        evidence_root=c["root"],
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
    )
    # try to reopen
    ref2, ch2 = _make_success_evidence(c, name="ok2.json")
    d2 = _mk_decision(
        c,
        decision_id="d2",
        target=AttemptReservationState.COMPLETED,
        expected=AttemptReservationState.FAILED,
        ref=ref2,
        ch=ch2,
    )
    with pytest.raises(
        ReconciliationError, match=r"Terminal|stale|reopen|Duplicate|Transition-specific|expected"
    ):
        apply_reconciliation(
            ledger=c["ledger"],
            decision=d2,
            expected_policy=c["policy"],
            evidence_root=c["root"],
            operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION,
        )
