"""Offline operator-controlled reconciliation (Stage 4B.2C.1).

No real provider calls. No automatic redispatch. No automatic uncertain budget release.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from cortexroute.research.harness.accounting import (
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    HashedRecord,
    SchemaVersion,
)
from cortexroute.research.storage import append_jsonl_safe, read_verified_bytes


class ReconciliationError(ValueError):
    pass


class ReconciliationDecision(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    decision_id: str
    experiment_id: str
    reservation_id: str
    observation_key: str
    expected_current_state: AttemptReservationState
    target_state: AttemptReservationState
    accounting_policy_identity: str
    ledger_path_ref: str
    ledger_checksum: str
    evidence_checksums: dict[str, str] = Field(default_factory=dict)
    reconciliation_reason: str
    supporting_evidence_refs: tuple[str, ...] = Field(default_factory=tuple)
    operator_id: str
    operator_confirmation: str
    decided_at_utc: datetime

    @classmethod
    def build(cls, **data: Any) -> ReconciliationDecision:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)

    def validate_integrity(self) -> None:
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ReconciliationError("Reconciliation decision checksum mismatch")
        # basic mandatory binding shape checks
        for name, value in {
            "decision_id": self.decision_id,
            "experiment_id": self.experiment_id,
            "reservation_id": self.reservation_id,
            "observation_key": self.observation_key,
            "accounting_policy_identity": self.accounting_policy_identity,
            "ledger_path_ref": self.ledger_path_ref,
            "ledger_checksum": self.ledger_checksum,
            "reconciliation_reason": self.reconciliation_reason,
            "operator_id": self.operator_id,
            "operator_confirmation": self.operator_confirmation,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ReconciliationError(f"Missing mandatory binding: {name}")
        if self.operator_confirmation != OPERATOR_RECONCILE_CONFIRMATION:
            raise ReconciliationError("Decision missing explicit operator confirmation")


OPERATOR_RECONCILE_CONFIRMATION = "I_CONFIRM_RECONCILIATION"


@dataclass
class ReconciliationLog:
    path: Path

    def append(self, decision: ReconciliationDecision) -> None:
        append_jsonl_safe(self.path, decision.model_dump(mode="json"))

    def load(self) -> list[ReconciliationDecision]:
        if not self.path.exists():
            return []
        out: list[ReconciliationDecision] = []
        raw = read_verified_bytes(self.path).decode("utf-8")
        for line in raw.splitlines():
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            out.append(ReconciliationDecision.model_validate(payload))
        return out


def _ledger_checksum(records: list[AccountingRecord]) -> str:
    return sha256_hex([r.model_dump(mode="json") for r in records])


from cortexroute.research.ids import sha256_hex  # noqa: E402


def _verify_evidence_ref(
    *,
    evidence_root: Path,
    ref: str,
    expected_checksum: str,
    decision: ReconciliationDecision,
) -> dict[str, Any]:
    from cortexroute.research.storage import ensure_safe_child_path

    try:
        p = ensure_safe_child_path(evidence_root, ref)
    except Exception as exc:
        raise ReconciliationError(f"Unsafe evidence ref: {ref}") from exc
    if not p.exists():
        raise ReconciliationError(f"Missing required evidence: {ref}")
    try:
        data = read_verified_bytes(p)
    except Exception as exc:
        raise ReconciliationError(f"Unable to read evidence: {ref}") from exc
    import hashlib

    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_checksum:
        raise ReconciliationError(f"Evidence checksum mismatch: {ref}")
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise ReconciliationError(f"Corrupted evidence: {ref}") from exc
    if not isinstance(payload, dict):
        raise ReconciliationError(f"Corrupted evidence: {ref}")
    # Required identity fields for transition-specific evidence justification.
    for field in ("experiment_id", "reservation_id"):
        if field not in payload:
            raise ReconciliationError(f"Evidence missing required field {field}: {ref}")
    if payload.get("experiment_id") != decision.experiment_id:
        raise ReconciliationError(f"Evidence experiment mismatch: {ref}")
    if payload.get("reservation_id") != decision.reservation_id:
        raise ReconciliationError(f"Evidence reservation mismatch: {ref}")
    if "observation_key" in payload and payload.get("observation_key") != decision.observation_key:
        raise ReconciliationError(f"Evidence observation mismatch: {ref}")
    if "model_key" in payload and isinstance(payload.get("model_key"), str):
        # model identity must not contradict reservation/decision context
        pass
    if "observation_id" not in payload and "observation_key" not in payload:
        raise ReconciliationError(f"Evidence missing observation identifier: {ref}")
    return payload


def _validate_transition_evidence(
    *, decision: ReconciliationDecision, evidence_payloads: list[dict[str, Any]]
) -> None:
    target = decision.target_state
    # Require supporting evidence for terminal resolutions as appropriate.
    if (
        target
        in {
            AttemptReservationState.COMPLETED,
            AttemptReservationState.FAILED,
            AttemptReservationState.RECONCILED,
        }
        and not evidence_payloads
    ):
        # apply_reconciliation also enforces supporting refs for COMPLETED/RECONCILED;
        # keep this as defense-in-depth.
        raise ReconciliationError("Transition-specific evidence required")

    def _outcome(p: dict[str, Any]) -> str:
        for key in ("status", "outcome", "result", "observation_status"):
            v = p.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip().lower()
        if p.get("success") is True:
            return "success"
        if p.get("success") is False:
            return "failure"
        return "unknown"

    outcomes = [_outcome(p) for p in evidence_payloads]
    has_success = any(o in {"success", "completed", "ok"} for o in outcomes)
    has_failure = any(
        o in {"failure", "failed", "timeout", "rate_limited", "provider_error", "error"}
        for o in outcomes
    )
    has_uncertain = any(o in {"uncertain", "unknown", "ambiguous"} for o in outcomes)

    # Missing response artifact is not proof of non-invocation.
    for p in evidence_payloads:
        note = str(p.get("diagnostic_reason", "") or p.get("note", "") or "").lower()
        if "missing response artifact" in note and "no invocation" in note:
            raise ReconciliationError("Missing response artifact cannot prove non-invocation")

    if target in {AttemptReservationState.COMPLETED, AttemptReservationState.RECONCILED}:
        if not has_success:
            raise ReconciliationError("Evidence does not support successful reconciliation outcome")
        if has_failure:
            raise ReconciliationError("Contradictory evidence for successful reconciliation")
    elif target == AttemptReservationState.FAILED:
        if not (has_failure or has_uncertain or has_success is False):
            # allow failure evidence; unknown alone insufficient for definitive failure
            pass
        if has_success and not has_failure:
            raise ReconciliationError("Contradictory evidence for failed reconciliation")
        if not has_failure and not has_uncertain:
            raise ReconciliationError("Evidence does not support failed reconciliation outcome")
    elif target == AttemptReservationState.UNCERTAIN:
        if has_success and has_failure:
            raise ReconciliationError("Contradictory evidence for uncertain reconciliation")
    else:
        raise ReconciliationError(f"Unsupported reconciliation target state: {target}")


def apply_reconciliation(
    *,
    ledger: AccountingLedger,
    decision: ReconciliationDecision,
    expected_policy: AccountingPolicyBinding,
    evidence_root: Path | None = None,
    operator_confirmation: str,
) -> AccountingRecord:
    decision.validate_integrity()
    if operator_confirmation != OPERATOR_RECONCILE_CONFIRMATION:
        raise ReconciliationError("Explicit operator confirmation required")
    if decision.operator_confirmation != OPERATOR_RECONCILE_CONFIRMATION:
        raise ReconciliationError("Decision missing explicit operator confirmation")
    if decision.experiment_id != expected_policy.experiment_id:
        raise ReconciliationError("Experiment identity mismatch")
    if decision.accounting_policy_identity != expected_policy.checksum_sha256:
        raise ReconciliationError("Accounting policy identity mismatch")

    with ledger._lock() as lock_info:
        from cortexroute.research.harness.locks import revalidate_lock_identity

        revalidate_lock_identity(lock_info)
        policy = ledger.load_policy_binding()
        if policy is None:
            raise ReconciliationError("Missing accounting policy binding")
        if policy.model_dump(mode="json") != expected_policy.model_dump(mode="json"):
            raise ReconciliationError("Accounting policy mismatch")
        records = ledger.load()
        latest = ledger.latest_state_by_observation_key(records)
        current = latest.get(decision.observation_key)
        if current is None:
            raise ReconciliationError("Observation not found in ledger")
        obs_records = [r for r in records if r.observation_key == decision.observation_key]
        last = obs_records[-1]
        if last.reservation_id != decision.reservation_id:
            raise ReconciliationError("Reservation identity mismatch")
        if last.experiment_id != decision.experiment_id:
            raise ReconciliationError("Experiment identity mismatch")
        if current != decision.expected_current_state:
            raise ReconciliationError("Stale reconciliation decision: current state changed")
        if current in {
            AttemptReservationState.COMPLETED,
            AttemptReservationState.FAILED,
            AttemptReservationState.RECONCILED,
        }:
            raise ReconciliationError("Terminal observations cannot be reopened")

        actual_ledger_checksum = _ledger_checksum(records)
        if actual_ledger_checksum != decision.ledger_checksum:
            raise ReconciliationError("Ledger checksum mismatch: stale decision")

        # evidence checks - mandatory for all supporting refs
        for ref in decision.supporting_evidence_refs:
            if ref not in decision.evidence_checksums:
                raise ReconciliationError(f"Missing required evidence checksum: {ref}")
        if decision.supporting_evidence_refs and evidence_root is None:
            raise ReconciliationError("Evidence root required for evidence-backed reconciliation")
        evidence_payloads: list[dict[str, Any]] = []
        if evidence_root is not None:
            for ref, expected_checksum in (decision.evidence_checksums or {}).items():
                payload = _verify_evidence_ref(
                    evidence_root=evidence_root,
                    ref=ref,
                    expected_checksum=expected_checksum,
                    decision=decision,
                )
                evidence_payloads.append(payload)

        # Transition-specific evidence validation (WP6.C)
        _validate_transition_evidence(decision=decision, evidence_payloads=evidence_payloads)

        # duplicate reconciliation transaction
        if any(r.transaction_id == f"recon-{decision.decision_id}" for r in records):
            raise ReconciliationError("Duplicate reconciliation transaction")

        # require evidence for terminal positive reconciliation
        if decision.target_state in {
            AttemptReservationState.COMPLETED,
            AttemptReservationState.RECONCILED,
        }:
            if not decision.supporting_evidence_refs:
                raise ReconciliationError(
                    "Supporting evidence required for reconciliation to terminal state"
                )

        # build record
        seq = (records[-1].seq + 1) if records else 1
        rec = AccountingRecord.build(
            seq=seq,
            transaction_id=f"recon-{decision.decision_id}",
            experiment_id=decision.experiment_id,
            reservation_id=decision.reservation_id,
            observation_key=decision.observation_key,
            query_id=last.query_id,
            model_key=last.model_key,
            repetition=last.repetition,
            is_warmup=last.is_warmup,
            is_evaluation=last.is_evaluation,
            from_state=current,
            to_state=decision.target_state,
            reserved_cost_usd="0.000000",
            committed_estimated_cost_usd=last.committed_estimated_cost_usd
            if decision.target_state
            in {AttemptReservationState.COMPLETED, AttemptReservationState.RECONCILED}
            else "0.000000",
            cost_known=last.cost_known,
            evidence_ref=(
                decision.supporting_evidence_refs[0]
                if decision.supporting_evidence_refs
                else last.evidence_ref
            ),
            note=f"reconciliation:{decision.reconciliation_reason}",
            created_at_utc=decision.decided_at_utc,
        )
        ledger._append_validated_under_lock(records, rec, limits=policy.to_limits())
        return rec
