"""Offline recovery inspection for controlled research execution (Stage 4B.2C.1).

Read-only. Never invokes adapters, never mutates ledger/evidence, never
releases uncertain budget automatically.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.ids import sha256_hex
from cortexroute.research.schemas.common import AttemptReservationState
from cortexroute.research.storage import (
    EvidenceStorageError,
    ensure_safe_child_path,
    read_verified_bytes,
)


class RecoveryClassification(StrEnum):
    NEVER_RESERVED = "never_reserved"
    RESERVED_NO_DISPATCH_INTENT = "reserved_no_dispatch_intent"
    DISPATCH_INTENT_RECORDED = "dispatch_intent_recorded"
    INVOCATION_OUTCOME_UNKNOWN = "invocation_outcome_unknown"
    EVIDENCE_PERSISTED_ACCOUNTING_NOT_FINALIZED = "evidence_persisted_accounting_not_finalized"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    RECONCILED = "reconciled"
    CORRUPTED_OR_INCONSISTENT = "corrupted_or_inconsistent"
    MISSING_INITIALIZED_LEDGER = "missing_initialized_ledger"
    MISSING_OR_MISMATCHED_ACCOUNTING_POLICY = "missing_or_mismatched_accounting_policy"
    MISSING_REQUIRED_ANCHOR = "missing_required_anchor"
    ANCHOR_INCONSISTENT = "anchor_inconsistent"


class RecoverySeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKING = "blocking"


@dataclass(frozen=True)
class RecoveryFinding:
    code: str
    severity: RecoverySeverity
    message: str
    observation_key: str | None = None
    reservation_id: str | None = None
    observed: dict[str, Any] = field(default_factory=dict)
    inferred: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttemptRecoveryState:
    observation_key: str
    reservation_id: str | None
    experiment_id: str | None
    latest_state: AttemptReservationState | None
    classification: RecoveryClassification
    findings: tuple[RecoveryFinding, ...]
    ledger_checksums: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    evidence_present: bool | None
    evidence_valid: bool | None
    blocked: bool


@dataclass(frozen=True)
class RecoveryReport:
    experiment_id: str | None
    checked_at_utc: datetime
    ledger_path: str
    policy_binding_path: str
    policy_present: bool
    policy_valid: bool
    ledger_present: bool
    ledger_valid: bool
    attempts: tuple[AttemptRecoveryState, ...]
    findings: tuple[RecoveryFinding, ...]
    blocked: bool
    anchor_path: str | None = None
    anchor_present: bool | None = None
    anchor_valid: bool | None = None
    integrity_mode: str = "legacy_unanchored"

    @property
    def ok(self) -> bool:
        return not self.blocked


def _now() -> datetime:
    return datetime.now(UTC)


def _safe_evidence_read(
    evidence_root: Path, ref: str
) -> tuple[Path | None, bytes | None, RecoveryFinding | None]:
    try:
        p = ensure_safe_child_path(evidence_root, ref)
    except EvidenceStorageError as exc:
        return (
            None,
            None,
            RecoveryFinding(
                code="evidence_path_unsafe",
                severity=RecoverySeverity.BLOCKING,
                message=f"Unsafe evidence reference: {type(exc).__name__}",
                observed={"ref": ref},
            ),
        )
    if not p.exists():
        return p, None, None
    try:
        data = read_verified_bytes(p)
    except Exception as exc:  # noqa: BLE001
        return (
            p,
            None,
            RecoveryFinding(
                code="evidence_read_failed",
                severity=RecoverySeverity.BLOCKING,
                message=f"Unable to read evidence: {type(exc).__name__}",
                observed={"ref": ref},
            ),
        )
    return p, data, None


def _validate_observation_payload(
    data: bytes,
    *,
    expected_experiment_id: str | None,
    expected_observation_id: str | None,
    expected_observation_key: str | None,
) -> list[RecoveryFinding]:
    findings: list[RecoveryFinding] = []
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [
            RecoveryFinding(
                code="evidence_corrupted",
                severity=RecoverySeverity.BLOCKING,
                message=f"Evidence JSON invalid: {type(exc).__name__}",
            )
        ]
    if not isinstance(payload, dict):
        return [
            RecoveryFinding(
                code="evidence_corrupted",
                severity=RecoverySeverity.BLOCKING,
                message="Evidence payload is not a JSON object",
            )
        ]
    checksum = payload.get("checksum_sha256")
    if not isinstance(checksum, str):
        findings.append(
            RecoveryFinding(
                code="evidence_checksum_missing",
                severity=RecoverySeverity.BLOCKING,
                message="Evidence checksum missing",
            )
        )
    else:
        expected = sha256_hex({k: v for k, v in payload.items() if k != "checksum_sha256"})
        if checksum != expected:
            findings.append(
                RecoveryFinding(
                    code="evidence_checksum_mismatch",
                    severity=RecoverySeverity.BLOCKING,
                    message="Evidence checksum mismatch",
                    observed={"checksum": checksum},
                )
            )
    obs_id = payload.get("observation_id")
    exp_id = payload.get("experiment_id")
    if expected_observation_id and obs_id != expected_observation_id:
        findings.append(
            RecoveryFinding(
                code="evidence_identity_mismatch",
                severity=RecoverySeverity.BLOCKING,
                message="Evidence observation_id mismatch",
                observed={"observation_id": obs_id},
                inferred={"expected_observation_id": expected_observation_id},
            )
        )
    if expected_experiment_id and exp_id != expected_experiment_id:
        findings.append(
            RecoveryFinding(
                code="evidence_identity_mismatch",
                severity=RecoverySeverity.BLOCKING,
                message="Evidence experiment_id mismatch",
                observed={"experiment_id": exp_id},
                inferred={"expected_experiment_id": expected_experiment_id},
            )
        )
    if expected_observation_key:
        # observation key is not stored inside observation; we can't assert equality, but can record.  # noqa: E501
        pass
    return findings


@dataclass
class RecoveryInspector:
    ledger_path: Path
    evidence_root: Path | None = None
    expected_policy: AccountingPolicyBinding | None = None
    experiment_id: str | None = None
    anchor_path: Path | None = None

    def inspect(self) -> RecoveryReport:
        checked_at = _now()
        findings: list[RecoveryFinding] = []
        attempts: list[AttemptRecoveryState] = []
        ledger = AccountingLedger(self.ledger_path, anchor_path=self.anchor_path)
        policy_present = ledger.policy_binding_path.exists()
        policy_valid = False
        ledger_present = self.ledger_path.exists()
        ledger_valid = False
        anchor_present: bool | None = None
        anchor_valid: bool | None = None
        integrity_mode = "legacy_unanchored"
        records: list[AccountingRecord] = []
        policy: AccountingPolicyBinding | None = None

        # Policy binding checks
        try:
            policy = ledger.load_policy_binding()
            if policy is not None:
                policy_valid = True
                if self.expected_policy is not None:
                    if policy.model_dump(mode="json") != self.expected_policy.model_dump(
                        mode="json"
                    ):
                        policy_valid = False
                        findings.append(
                            RecoveryFinding(
                                code="accounting_policy_mismatch",
                                severity=RecoverySeverity.BLOCKING,
                                message="Accounting policy binding mismatch",
                                observed={"policy_checksum": policy.checksum_sha256},
                                inferred={
                                    "expected_checksum": self.expected_policy.checksum_sha256
                                },
                            )
                        )
            else:
                if self.expected_policy is not None:
                    findings.append(
                        RecoveryFinding(
                            code="missing_accounting_policy",
                            severity=RecoverySeverity.BLOCKING,
                            message="Missing accounting policy binding",
                        )
                    )
        except AccountingError as exc:
            findings.append(
                RecoveryFinding(
                    code="accounting_policy_corrupted",
                    severity=RecoverySeverity.BLOCKING,
                    message=f"Invalid accounting policy binding: {type(exc).__name__}",
                )
            )

        # Integrity policy / anchor checks
        try:
            ledger.load_integrity_policy()
        except AccountingError as exc:
            findings.append(
                RecoveryFinding(
                    code="integrity_policy_invalid",
                    severity=RecoverySeverity.BLOCKING,
                    message=f"Invalid integrity policy: {type(exc).__name__}",
                )
            )
        if ledger.integrity_policy is not None:
            integrity_mode = str(ledger.integrity_policy.integrity_mode.value)
            anchor_present = ledger.anchor_path.exists() if ledger.anchor_path else False
            if not anchor_present:
                findings.append(
                    RecoveryFinding(
                        code="missing_required_anchor",
                        severity=RecoverySeverity.BLOCKING,
                        message="Missing required integrity anchor",
                    )
                )
        elif self.anchor_path is not None:
            anchor_present = self.anchor_path.exists()
            integrity_mode = "local_external_limited"
        # If anchor exists but ledger is missing, that's blocking.
        if anchor_present and not ledger_present:
            findings.append(
                RecoveryFinding(
                    code="ledger_missing_anchor_present",
                    severity=RecoverySeverity.BLOCKING,
                    message="Ledger missing while integrity anchor exists",
                )
            )

        # Ledger checks
        try:
            records = ledger.load()
            ledger_valid = True
            if ledger.integrity_policy is not None:
                anchor_valid = True
        except AccountingError as exc:
            msg = str(exc)
            if "Anchor verification failed" in msg or (
                "anchor" in msg.lower() and "integrity" in msg.lower()
            ):
                anchor_valid = False
                findings.append(
                    RecoveryFinding(
                        code="anchor_inconsistent",
                        severity=RecoverySeverity.BLOCKING,
                        message=f"Anchor/ledger integrity verification failed: {type(exc).__name__}",  # noqa: E501
                        observed={"detail": msg[:300]},
                    )
                )
                # try loading records without anchor verification for inspection
                try:
                    # raw load bypassing anchor: temporarily disable anchor requirement
                    saved_mode = ledger.integrity_mode
                    ledger.integrity_mode = "legacy_unanchored"
                    ledger._integrity_policy_loaded = True
                    records = []
                    if ledger.path.exists():
                        try:
                            raw = read_verified_bytes(ledger.path).decode("utf-8")
                        except Exception:  # noqa: BLE001
                            raw = ""
                        for _i, line in enumerate(raw.splitlines(), start=1):
                            text = line.strip()
                            if not text:
                                continue
                            try:
                                payload = json.loads(text)
                                records.append(AccountingRecord.model_validate(payload))
                            except Exception:  # noqa: BLE001
                                records = []
                                break
                    ledger.integrity_mode = saved_mode
                except Exception:  # noqa: BLE001
                    records = []
                ledger_valid = False
            elif "Missing initialized ledger" in msg:
                findings.append(
                    RecoveryFinding(
                        code="missing_initialized_ledger",
                        severity=RecoverySeverity.BLOCKING,
                        message="Missing initialized ledger",
                    )
                )
                records = []
                ledger_valid = False
            else:
                findings.append(
                    RecoveryFinding(
                        code="ledger_corrupted",
                        severity=RecoverySeverity.BLOCKING,
                        message=f"Ledger invalid/corrupted: {type(exc).__name__}",
                    )
                )
                records = []
                ledger_valid = False

        exp_id = self.experiment_id or (
            policy.experiment_id if policy else (records[0].experiment_id if records else None)
        )

        # Group records by observation key
        by_obs: dict[str, list[AccountingRecord]] = {}
        for r in records:
            by_obs.setdefault(r.observation_key, []).append(r)

        referenced_refs: set[str] = set()
        for obs_key, recs in by_obs.items():
            recs_sorted = sorted(recs, key=lambda r: r.seq)
            latest = recs_sorted[-1]
            latest_state = latest.to_state
            reservation_id = latest.reservation_id
            obs_findings: list[RecoveryFinding] = []
            evidence_refs = tuple(sorted({r.evidence_ref for r in recs_sorted if r.evidence_ref}))
            for ref in evidence_refs:
                referenced_refs.add(ref)
            evidence_present = None
            evidence_valid = None
            if evidence_refs and self.evidence_root is not None:
                evidence_present = True
                evidence_valid = True
                for ref in evidence_refs:
                    p, data, ferr = _safe_evidence_read(self.evidence_root, ref)
                    if ferr is not None:
                        obs_findings.append(ferr)
                        evidence_valid = False
                        continue
                    if data is None:
                        evidence_present = False
                        evidence_valid = False
                        obs_findings.append(
                            RecoveryFinding(
                                code="evidence_missing",
                                severity=RecoverySeverity.BLOCKING,
                                message="Referenced evidence missing",
                                observation_key=obs_key,
                                reservation_id=reservation_id,
                                observed={"ref": ref},
                            )
                        )
                        continue
                    # best effort identity check
                    obs_findings.extend(
                        _validate_observation_payload(
                            data,
                            expected_experiment_id=exp_id,
                            expected_observation_id=None,
                            expected_observation_key=obs_key,
                        )
                    )
                    # Link response artifacts so they are not treated as orphaned.
                    try:
                        payload = json.loads(data.decode("utf-8"))
                    except Exception:  # noqa: BLE001
                        payload = None
                    if isinstance(payload, dict):
                        rr = payload.get("response_artifact_ref")
                        if isinstance(rr, str) and rr:
                            referenced_refs.add(rr)
            elif evidence_refs and self.evidence_root is None:
                evidence_present = None
                evidence_valid = None
                obs_findings.append(
                    RecoveryFinding(
                        code="evidence_root_unavailable",
                        severity=RecoverySeverity.WARNING,
                        message="Evidence root not provided; cannot verify evidence refs",
                        observation_key=obs_key,
                        reservation_id=reservation_id,
                    )
                )

            classification = self._classify(
                latest_state,
                evidence_present=evidence_present,
                evidence_valid=evidence_valid,
                obs_findings=obs_findings,
            )
            blocked = any(
                f.severity in {RecoverySeverity.ERROR, RecoverySeverity.BLOCKING}
                for f in obs_findings
            ) or classification in {
                RecoveryClassification.CORRUPTED_OR_INCONSISTENT,
                RecoveryClassification.MISSING_INITIALIZED_LEDGER,
                RecoveryClassification.MISSING_OR_MISMATCHED_ACCOUNTING_POLICY,
                RecoveryClassification.INVOCATION_OUTCOME_UNKNOWN,
                RecoveryClassification.EVIDENCE_PERSISTED_ACCOUNTING_NOT_FINALIZED,
                RecoveryClassification.RESERVED_NO_DISPATCH_INTENT,
                RecoveryClassification.DISPATCH_INTENT_RECORDED,
            }
            # Terminal states are not blocked unless evidence inconsistent
            if latest_state in {
                AttemptReservationState.COMPLETED,
                AttemptReservationState.FAILED,
                AttemptReservationState.RECONCILED,
            }:
                if not any(
                    f.severity in {RecoverySeverity.ERROR, RecoverySeverity.BLOCKING}
                    for f in obs_findings
                ):
                    blocked = False
            if latest_state == AttemptReservationState.UNCERTAIN:
                blocked = True
            attempts.append(
                AttemptRecoveryState(
                    observation_key=obs_key,
                    reservation_id=reservation_id,
                    experiment_id=latest.experiment_id,
                    latest_state=latest_state,
                    classification=classification,
                    findings=tuple(obs_findings),
                    ledger_checksums=tuple(r.checksum_sha256 for r in recs_sorted),
                    evidence_refs=evidence_refs,
                    evidence_present=evidence_present,
                    evidence_valid=evidence_valid,
                    blocked=blocked,
                )
            )

        # Orphaned evidence detection
        if self.evidence_root is not None and self.evidence_root.exists() and exp_id:
            exp_dir = self.evidence_root / exp_id
            if exp_dir.exists():
                try:
                    for p in exp_dir.rglob("*.json"):
                        try:
                            rel = str(p.relative_to(self.evidence_root))
                        except Exception:  # noqa: BLE001
                            continue
                        if rel not in referenced_refs:
                            findings.append(
                                RecoveryFinding(
                                    code="evidence_orphaned",
                                    severity=RecoverySeverity.WARNING,
                                    message="Evidence file not referenced by ledger",
                                    observed={"ref": rel},
                                )
                            )
                except OSError as exc:
                    findings.append(
                        RecoveryFinding(
                            code="evidence_scan_failed",
                            severity=RecoverySeverity.BLOCKING,
                            message=f"Unable to scan evidence: {type(exc).__name__}",
                        )
                    )

        top_blocked = any(
            f.severity in {RecoverySeverity.ERROR, RecoverySeverity.BLOCKING} for f in findings
        ) or any(a.blocked for a in attempts)
        if not ledger_valid:
            top_blocked = True
        if self.expected_policy is not None and not policy_valid:
            top_blocked = True

        return RecoveryReport(
            experiment_id=exp_id,
            checked_at_utc=checked_at,
            ledger_path=str(self.ledger_path),
            policy_binding_path=str(ledger.policy_binding_path),
            policy_present=policy_present,
            policy_valid=policy_valid,
            ledger_present=ledger_present,
            ledger_valid=ledger_valid,
            attempts=tuple(sorted(attempts, key=lambda a: a.observation_key)),
            findings=tuple(findings),
            blocked=top_blocked,
            anchor_path=str(self.anchor_path)
            if self.anchor_path
            else (str(ledger.anchor_path) if ledger.anchor_path else None),
            anchor_present=anchor_present,
            anchor_valid=anchor_valid,
            integrity_mode=integrity_mode,
        )

    def _classify(
        self,
        latest_state: AttemptReservationState | None,
        *,
        evidence_present: bool | None,
        evidence_valid: bool | None,
        obs_findings: list[RecoveryFinding],
    ) -> RecoveryClassification:
        if any(
            (
                f.severity in {RecoverySeverity.ERROR, RecoverySeverity.BLOCKING}
                and f.code.startswith("evidence_")
            )
            or f.code in {"ledger_corrupted"}
            for f in obs_findings
        ):
            # evidence problems are inconsistent/corrupted from recovery perspective
            if any(
                f.code
                in {
                    "evidence_corrupted",
                    "evidence_checksum_mismatch",
                    "evidence_identity_mismatch",
                    "evidence_path_unsafe",
                    "evidence_read_failed",
                }
                for f in obs_findings
            ):
                return RecoveryClassification.CORRUPTED_OR_INCONSISTENT
        if latest_state is None:
            return RecoveryClassification.NEVER_RESERVED
        if latest_state == AttemptReservationState.RESERVED:
            return RecoveryClassification.RESERVED_NO_DISPATCH_INTENT
        if latest_state == AttemptReservationState.DISPATCHED:
            if evidence_present is True and evidence_valid is True:
                return RecoveryClassification.EVIDENCE_PERSISTED_ACCOUNTING_NOT_FINALIZED
            return RecoveryClassification.INVOCATION_OUTCOME_UNKNOWN
        if latest_state == AttemptReservationState.COMPLETED:
            return RecoveryClassification.COMPLETED
        if latest_state == AttemptReservationState.FAILED:
            return RecoveryClassification.FAILED
        if latest_state == AttemptReservationState.UNCERTAIN:
            return RecoveryClassification.UNCERTAIN
        if latest_state == AttemptReservationState.RECONCILED:
            return RecoveryClassification.RECONCILED
        return RecoveryClassification.CORRUPTED_OR_INCONSISTENT
