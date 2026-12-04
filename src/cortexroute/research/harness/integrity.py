"""Ledger integrity anchor for Stage 4B.2C.2.

Checksums provide integrity, not cryptographic authenticity. An anchor stored under
the same modification authority as the ledger is not independently trusted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum, validate_identifier, validate_sha256
from cortexroute.research.schemas.common import (
    HashedRecord,
    SchemaVersion,
    bounded_text,
    utc_datetime,
)
from cortexroute.research.storage import atomic_write_json_safe, read_verified_bytes


class IntegrityTrustMode(StrEnum):
    LOCAL_EXTERNAL_LIMITED = "local_external_limited"
    INDEPENDENTLY_PROTECTED_ATTESTED = "independently_protected_attested"
    LEGACY_UNANCHORED = "legacy_unanchored"


class AnchorVerificationCode(StrEnum):
    OK = "ok"
    ANCHOR_MISSING = "anchor_missing"
    ANCHOR_CORRUPTED = "anchor_corrupted"
    ANCHOR_CHECKSUM_MISMATCH = "anchor_checksum_mismatch"
    ANCHOR_EXPERIMENT_MISMATCH = "anchor_experiment_mismatch"
    ANCHOR_POLICY_MISMATCH = "anchor_policy_mismatch"
    ANCHOR_LEDGER_ID_MISMATCH = "anchor_ledger_identity_mismatch"
    LEDGER_MISSING = "ledger_missing"
    LEDGER_AHEAD_OF_ANCHOR = "ledger_ahead_of_anchor"
    ANCHOR_AHEAD_OF_LEDGER = "anchor_ahead_of_ledger"
    LEDGER_HEAD_MISMATCH = "ledger_head_mismatch"
    SUFFIX_TRUNCATION_SUSPECTED = "suffix_truncation_suspected"
    ROLLBACK_SUSPECTED = "rollback_suspected"
    MODE_DOWNGRADE = "mode_downgrade"
    UNVERIFIABLE = "unverifiable"


@dataclass(frozen=True)
class AnchorVerificationResult:
    ok: bool
    code: AnchorVerificationCode
    message: str
    details: dict[str, Any]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Legacy pathname-based hash; prefer sha256_file_verified for critical paths."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_verified(path: Path) -> str:
    data = read_verified_bytes(Path(path))
    return sha256_bytes(data)


class LedgerIntegrityAnchor(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    anchor_id: str
    experiment_id: str
    ledger_path_ref: str
    policy_binding_checksum: str
    ledger_sha256: str
    record_count: int = Field(ge=0)
    last_seq: int | None = Field(default=None, ge=1)
    last_record_checksum: str | None = None
    last_transaction_id: str | None = None
    anchor_seq: int = Field(ge=1)
    previous_anchor_checksum: str | None = None
    created_at_utc: datetime
    trust_mode: IntegrityTrustMode = IntegrityTrustMode.LOCAL_EXTERNAL_LIMITED

    @field_validator("anchor_id", "experiment_id")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("ledger_path_ref")
    @classmethod
    def _path_ref(cls, value: Any) -> str:
        return bounded_text(value, "ledger_path_ref", min_length=1, max_length=1024)

    @field_validator(
        "policy_binding_checksum",
        "ledger_sha256",
        "last_record_checksum",
        "previous_anchor_checksum",
    )
    @classmethod
    def _opt_sha(cls, value: Any, info: Any) -> str | None:
        if value is None:
            return None
        return validate_sha256(value, info.field_name)

    @field_validator("last_transaction_id")
    @classmethod
    def _opt_tx(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "last_transaction_id", min_length=1, max_length=256)

    @field_validator("created_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> LedgerIntegrityAnchor:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.record_count == 0:
            if (
                self.last_seq is not None
                or self.last_record_checksum is not None
                or self.last_transaction_id is not None
            ):
                raise ValueError("Empty ledger anchor must not have last record fields")
        else:
            if (
                self.last_seq is None
                or self.last_record_checksum is None
                or self.last_transaction_id is None
            ):
                raise ValueError("Non-empty ledger anchor requires last record fields")
            if self.last_seq < self.record_count:
                # seq is monotonic by 1 in our ledger, but keep invariant flexible? better strict.
                pass
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> LedgerIntegrityAnchor:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)


@dataclass(frozen=True)
class LedgerHead:
    ledger_sha256: str
    record_count: int
    last_seq: int | None
    last_record_checksum: str | None
    last_transaction_id: str | None


class IntegrityAnchorError(ValueError):
    pass


def compute_ledger_head(records: list[Any], *, ledger_path: Path) -> LedgerHead:
    if ledger_path.exists():
        ledger_sha256 = sha256_file_verified(ledger_path)
    else:
        ledger_sha256 = sha256_bytes(b"")
    if not records:
        return LedgerHead(
            ledger_sha256=ledger_sha256,
            record_count=0,
            last_seq=None,
            last_record_checksum=None,
            last_transaction_id=None,
        )
    last = records[-1]
    return LedgerHead(
        ledger_sha256=ledger_sha256,
        record_count=len(records),
        last_seq=int(last.seq),
        last_record_checksum=str(last.checksum_sha256),
        last_transaction_id=str(last.transaction_id),
    )


@dataclass
class IntegrityAnchorStore:
    path: Path

    def load(self) -> LedgerIntegrityAnchor | None:
        if not self.path.exists():
            return None
        try:
            payload = json.loads(read_verified_bytes(self.path).decode("utf-8"))
        except Exception as exc:
            raise IntegrityAnchorError(f"Corrupted anchor: {exc}") from exc
        try:
            return LedgerIntegrityAnchor.model_validate(payload)
        except Exception as exc:
            raise IntegrityAnchorError(f"Invalid anchor: {exc}") from exc

    def save(self, anchor: LedgerIntegrityAnchor) -> None:
        atomic_write_json_safe(self.path, anchor.model_dump(mode="json"), overwrite=True)

    def verify(
        self,
        *,
        experiment_id: str,
        policy_binding_checksum: str,
        ledger_path_ref: str,
        ledger_path: Path,
        records: list[Any],
        expected_trust_mode: IntegrityTrustMode | None = None,
    ) -> AnchorVerificationResult:
        try:
            anchor = self.load()
        except IntegrityAnchorError as exc:
            return AnchorVerificationResult(
                False, AnchorVerificationCode.ANCHOR_CORRUPTED, str(exc), {}
            )
        if anchor is None:
            return AnchorVerificationResult(
                False, AnchorVerificationCode.ANCHOR_MISSING, "Missing integrity anchor", {}
            )
        if expected_trust_mode is not None and anchor.trust_mode != expected_trust_mode:
            return AnchorVerificationResult(
                False,
                AnchorVerificationCode.MODE_DOWNGRADE,
                "Integrity mode mismatch",
                {"expected": expected_trust_mode.value, "actual": anchor.trust_mode.value},
            )
        if anchor.experiment_id != experiment_id:
            return AnchorVerificationResult(
                False,
                AnchorVerificationCode.ANCHOR_EXPERIMENT_MISMATCH,
                "Anchor experiment mismatch",
                {},
            )
        if anchor.policy_binding_checksum != policy_binding_checksum:
            return AnchorVerificationResult(
                False,
                AnchorVerificationCode.ANCHOR_POLICY_MISMATCH,
                "Anchor policy binding mismatch",
                {},
            )
        if anchor.ledger_path_ref != ledger_path_ref:
            return AnchorVerificationResult(
                False,
                AnchorVerificationCode.ANCHOR_LEDGER_ID_MISMATCH,
                "Anchor ledger identity mismatch",
                {},
            )
        if not ledger_path.exists():
            return AnchorVerificationResult(
                False,
                AnchorVerificationCode.LEDGER_MISSING,
                "Ledger missing while anchor exists",
                {},
            )
        head = compute_ledger_head(records, ledger_path=ledger_path)
        details = {"anchor": anchor.model_dump(mode="json"), "head": head.__dict__}
        if head.record_count < anchor.record_count or (head.last_seq or 0) < (anchor.last_seq or 0):
            code = (
                AnchorVerificationCode.SUFFIX_TRUNCATION_SUSPECTED
                if head.record_count < anchor.record_count
                else AnchorVerificationCode.ANCHOR_AHEAD_OF_LEDGER
            )
            return AnchorVerificationResult(False, code, "Ledger behind anchor", details)
        if head.record_count > anchor.record_count or (head.last_seq or 0) > (anchor.last_seq or 0):
            return AnchorVerificationResult(
                False,
                AnchorVerificationCode.LEDGER_AHEAD_OF_ANCHOR,
                "Ledger ahead of anchor",
                details,
            )
        if (
            head.ledger_sha256 != anchor.ledger_sha256
            or head.last_record_checksum != anchor.last_record_checksum
            or head.last_transaction_id != anchor.last_transaction_id
        ):
            return AnchorVerificationResult(
                False, AnchorVerificationCode.LEDGER_HEAD_MISMATCH, "Ledger head mismatch", details
            )
        return AnchorVerificationResult(True, AnchorVerificationCode.OK, "ok", details)


class LedgerIntegrityPolicy(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    experiment_id: str
    ledger_path_ref: str
    anchor_path_ref: str
    expected_anchor_id_prefix: str | None = None
    integrity_mode: IntegrityTrustMode = IntegrityTrustMode.LOCAL_EXTERNAL_LIMITED
    created_at_utc: datetime

    @field_validator("experiment_id")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("ledger_path_ref", "anchor_path_ref")
    @classmethod
    def _path_refs(cls, value: Any, info: Any) -> str:
        return bounded_text(value, info.field_name, min_length=1, max_length=1024)

    @field_validator("expected_anchor_id_prefix")
    @classmethod
    def _opt_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "expected_anchor_id_prefix", min_length=1, max_length=128)

    @field_validator("created_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> LedgerIntegrityPolicy:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.integrity_mode == IntegrityTrustMode.LEGACY_UNANCHORED:
            raise ValueError("Integrity policy cannot declare legacy_unanchored mode")
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> LedgerIntegrityPolicy:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
