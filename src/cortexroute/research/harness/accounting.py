"""Authoritative append-only accounting ledger for controlled research execution.

Stage 4B.2A provides accounting foundations only: no provider dispatch.
Monetary amounts are application-side accounting records and do not guarantee
provider actual billed amounts.
"""

from __future__ import annotations

import json
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.harness.locks import advisory_lock
from cortexroute.research.ids import record_checksum, validate_identifier
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    deep_freeze,
    finite_decimal,
    utc_datetime,
)
from cortexroute.research.storage import (
    append_jsonl_safe,
    atomic_write_json_safe,
    atomic_write_text_safe,
    read_verified_bytes,
)

USD_QUANT = Decimal("0.000001")


class AccountingError(ValueError):
    pass


def money(value: Any, field: str) -> Decimal:
    amount = finite_decimal(value, field)
    # Reject absurdly large values to avoid overflow/abuse in accounting.
    if amount > Decimal("1000000"):
        raise AccountingError(f"{field} out of range")
    return amount.quantize(USD_QUANT)


def money_str(value: Decimal) -> str:
    return format(value.quantize(USD_QUANT), "f")


@dataclass(frozen=True)
class AccountingLimits:
    max_total_requests: int
    max_requests_per_model: dict[str, int]
    per_request_cost_ceiling_usd: Decimal
    aggregate_cost_ceiling_usd: Decimal
    max_warmup_requests: int = 0

    def __post_init__(self) -> None:
        from cortexroute.research.schemas.common import deep_freeze

        object.__setattr__(
            self, "max_requests_per_model", deep_freeze(dict(self.max_requests_per_model))
        )

    @classmethod
    def from_authorization(cls, authorization: Any) -> AccountingLimits:
        return cls(
            max_total_requests=authorization.max_total_requests,
            max_requests_per_model=dict(authorization.max_requests_per_model),
            per_request_cost_ceiling_usd=Decimal(authorization.per_request_cost_ceiling_usd),
            aggregate_cost_ceiling_usd=Decimal(authorization.aggregate_cost_ceiling_usd),
            max_warmup_requests=authorization.approved_warmup_requests,
        )


class AccountingPolicyBinding(HashedRecord):
    """Durable authorized accounting-policy binding for empirical preflight/execution.

    Persisted next to the ledger to prevent silent policy replacement across restarts.
    Checksums provide integrity, not cryptographic operator authenticity.
    """

    schema_version: SchemaVersion = SchemaVersion.V1_0
    experiment_id: str
    manifest_sha256: str
    manifest_binding_sha256: str
    authorization_id: str
    authorization_sha256: str
    allowed_provider_model_pairs: tuple[str, ...] = Field(min_length=1)
    max_total_requests: int = Field(ge=1, le=10_000)
    max_requests_per_model: dict[str, int] = Field(default_factory=dict)
    max_warmup_requests: int = Field(ge=0, le=10_000)
    per_request_cost_ceiling_usd: str
    aggregate_cost_ceiling_usd: str
    policy_version: str = "stage4b2a-q3-v1"

    @field_validator(
        "experiment_id",
        "manifest_sha256",
        "manifest_binding_sha256",
        "authorization_id",
        "authorization_sha256",
        "policy_version",
        "per_request_cost_ceiling_usd",
        "aggregate_cost_ceiling_usd",
    )
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return bounded_text(value, info.field_name, min_length=1, max_length=256)

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> AccountingPolicyBinding:
        object.__setattr__(
            self, "max_requests_per_model", deep_freeze(dict(self.max_requests_per_model))
        )
        object.__setattr__(
            self,
            "allowed_provider_model_pairs",
            deep_freeze(tuple(self.allowed_provider_model_pairs)),
        )
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> AccountingPolicyBinding:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)

    @classmethod
    def from_authorization(
        cls, *, manifest: Any, binding: Any, authorization: Any
    ) -> AccountingPolicyBinding:
        pairs = []
        for p in authorization.allowed_provider_model_pairs or []:
            if hasattr(p, "model_key") and hasattr(p, "provider"):
                mk = str(p.model_key)
                if "/" in mk:
                    pairs.append(mk)
                else:
                    prov = getattr(p.provider, "value", p.provider)
                    pairs.append(f"{prov}/{mk.split('/', 1)[-1]}")

            else:
                pairs.append(str(p))
        warmups = getattr(authorization, "approved_warmup_requests", None)
        if warmups is None:
            warmups = getattr(authorization, "configured_warmup_requests", 0)
        # Real auths bind accounting_policy_sha256, creating a circular dependency if policy
        # stores the full auth checksum. Use a canonical non-circular identity instead.
        if getattr(authorization, "real_auth_version", None) and hasattr(
            authorization, "canonical_non_circular_identity_sha256"
        ):
            auth_sha = authorization.canonical_non_circular_identity_sha256()
        else:
            auth_sha = authorization.checksum_sha256
        return cls.build(
            experiment_id=manifest.experiment_id,
            manifest_sha256=manifest.checksum_sha256,
            manifest_binding_sha256=binding.checksum_sha256,
            authorization_id=authorization.approval_id,
            authorization_sha256=auth_sha,
            allowed_provider_model_pairs=tuple(sorted(pairs)),
            max_total_requests=authorization.max_total_requests,
            max_requests_per_model=dict(authorization.max_requests_per_model),
            max_warmup_requests=int(warmups or 0),
            per_request_cost_ceiling_usd=str(authorization.per_request_cost_ceiling_usd),
            aggregate_cost_ceiling_usd=str(authorization.aggregate_cost_ceiling_usd),
            policy_version="stage4b2a-q3-v1",
        )

    def to_limits(self) -> AccountingLimits:
        return AccountingLimits(
            max_total_requests=self.max_total_requests,
            max_requests_per_model=dict(self.max_requests_per_model),
            per_request_cost_ceiling_usd=Decimal(self.per_request_cost_ceiling_usd),
            aggregate_cost_ceiling_usd=Decimal(self.aggregate_cost_ceiling_usd),
            max_warmup_requests=self.max_warmup_requests,
        )


LEGAL_TRANSITIONS: dict[AttemptReservationState, set[AttemptReservationState]] = {
    AttemptReservationState.RESERVED: {
        AttemptReservationState.DISPATCHED,
        AttemptReservationState.FAILED,
        AttemptReservationState.UNCERTAIN,
    },
    AttemptReservationState.DISPATCHED: {
        AttemptReservationState.COMPLETED,
        AttemptReservationState.FAILED,
        AttemptReservationState.UNCERTAIN,
    },
    AttemptReservationState.UNCERTAIN: {
        AttemptReservationState.RECONCILED,
        AttemptReservationState.COMPLETED,
        AttemptReservationState.FAILED,
    },
    AttemptReservationState.RECONCILED: set(),
    AttemptReservationState.COMPLETED: set(),
    AttemptReservationState.FAILED: set(),
}


class BudgetSummary(ResearchStrictModel):
    experiment_id: str
    total_reserved_usd: str = "0.000000"
    total_committed_estimated_usd: str = "0.000000"
    total_actual_billed_usd: str = "0.000000"
    total_uncertain_usd: str = "0.000000"
    local_compute_cost_usd: str = "0.000000"
    local_compute_cost_applicable: bool = False
    total_requests: int = 0
    evaluation_requests: int = 0
    warmup_requests: int = 0
    per_model_requests: dict[str, int] = Field(default_factory=dict)
    uncertain_reservations: int = 0


class AccountingRecord(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    seq: int = Field(ge=1)
    transaction_id: str
    experiment_id: str
    reservation_id: str
    observation_key: str
    query_id: str
    model_key: str
    repetition: int = Field(ge=1, le=10)
    is_warmup: bool = False
    is_evaluation: bool = True
    from_state: AttemptReservationState | None = None
    to_state: AttemptReservationState
    reserved_cost_usd: str = "0.000000"
    committed_estimated_cost_usd: str = "0.000000"
    actual_billed_cost_usd: str | None = None
    local_compute_cost_usd: str = "0.000000"
    local_compute_cost_applicable: bool = False
    cost_known: bool = True
    evidence_ref: str | None = None
    note: str | None = None
    created_at_utc: datetime

    @field_validator(
        "transaction_id",
        "experiment_id",
        "reservation_id",
        "observation_key",
        "query_id",
        "model_key",
    )
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("reserved_cost_usd", "committed_estimated_cost_usd", "local_compute_cost_usd")
    @classmethod
    def _money(cls, value: Any, info: Any) -> str:
        return money_str(money(value, info.field_name))

    @field_validator("actual_billed_cost_usd")
    @classmethod
    def _opt_money(cls, value: Any) -> str | None:
        if value is None:
            return None
        return money_str(money(value, "actual_billed_cost_usd"))

    @field_validator("created_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @field_validator("evidence_ref", "note")
    @classmethod
    def _opt_text(cls, value: Any, info: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, info.field_name, min_length=1, max_length=512)

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> AccountingRecord:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.is_warmup and self.is_evaluation:
            raise ValueError("record cannot be both warmup and evaluation")
        if self.actual_billed_cost_usd is not None and not self.evidence_ref:
            raise ValueError("actual_billed_cost_usd requires evidence_ref")
        if (
            not self.cost_known
            and Decimal(self.reserved_cost_usd) <= 0
            and self.to_state == AttemptReservationState.RESERVED
        ):
            raise ValueError("Unknown monetary cost cannot be treated as zero")
        if self.from_state is not None:
            allowed = LEGAL_TRANSITIONS.get(self.from_state, set())
            if self.to_state not in allowed:
                raise ValueError(
                    f"Illegal transition {self.from_state.value} -> {self.to_state.value}"
                )
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> AccountingRecord:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)


@dataclass
class AccountingLedger:
    path: Path
    lock_path: Path | None = None
    bound_experiment_id: str | None = None
    bound_limits: AccountingLimits | None = None
    _limits_bound: bool = False
    policy_binding: AccountingPolicyBinding | None = None
    _policy_binding_loaded: bool = False
    anchor_path: Path | None = None
    integrity_mode: str = "legacy_unanchored"  # legacy_unanchored|local_external_limited|independently_protected_attested  # noqa: E501
    integrity_policy: Any = None
    _integrity_policy_loaded: bool = False
    strict_integrity: bool = False

    @property
    def policy_binding_path(self) -> Path:
        return self.path.with_name(self.path.name + ".policy.json")

    @property
    def integrity_policy_path(self) -> Path:
        return self.path.with_name(self.path.name + ".integrity.json")

    @property
    def anchor_store(self) -> Any:
        if self.anchor_path is None:
            return None
        from cortexroute.research.harness.integrity import IntegrityAnchorStore

        return IntegrityAnchorStore(self.anchor_path)

    def _require_anchor(self) -> bool:
        return self.integrity_mode != "legacy_unanchored"

    def bind(self, *, experiment_id: str, limits: AccountingLimits) -> None:
        if self._limits_bound:
            if self.bound_experiment_id != experiment_id or self.bound_limits != limits:
                raise AccountingError(
                    "Accounting ledger already bound to different experiment/limits"
                )
            return
        self.bound_experiment_id = experiment_id
        self.bound_limits = limits
        self._limits_bound = True

    def load_integrity_policy(self) -> Any:
        p = self.integrity_policy_path
        if not p.exists():
            self.integrity_policy = None
            self._integrity_policy_loaded = True
            if self.strict_integrity:
                raise AccountingError("Missing integrity policy for strict anchored execution")
            if self.anchor_path is not None and Path(self.anchor_path).exists():
                raise AccountingError(
                    "Integrity policy missing while anchor exists; cannot silently downgrade"
                )
            return None
        try:
            from cortexroute.research.harness.integrity import LedgerIntegrityPolicy

            payload = json.loads(read_verified_bytes(p).decode("utf-8"))
            policy = LedgerIntegrityPolicy.model_validate(payload)
        except Exception as exc:
            raise AccountingError(f"Invalid ledger integrity policy: {exc}") from exc
        self.integrity_policy = policy
        self._integrity_policy_loaded = True
        self.integrity_mode = str(policy.integrity_mode.value)
        # Bind anchor path from policy; never downgrade or redirect silently.
        policy_anchor = Path(policy.anchor_path_ref)
        if self.anchor_path is None:
            self.anchor_path = policy_anchor
        elif self.anchor_path != policy_anchor:
            raise AccountingError(
                "Integrity anchor path mismatch; anchored experiment cannot be redirected"
            )
        return policy

    def load_policy_binding(self) -> AccountingPolicyBinding | None:
        p = self.policy_binding_path
        if not p.exists():
            self.policy_binding = None
            self._policy_binding_loaded = True
            self.load_integrity_policy()
            return None
        try:
            payload = json.loads(read_verified_bytes(p).decode("utf-8"))
            binding = AccountingPolicyBinding.model_validate(payload)
        except Exception as exc:
            raise AccountingError(f"Invalid accounting policy binding: {exc}") from exc
        self.policy_binding = binding
        self._policy_binding_loaded = True
        self.bound_experiment_id = binding.experiment_id
        self.bound_limits = binding.to_limits()
        self._limits_bound = True
        self.load_integrity_policy()
        return binding

    def bind_authorized(self, binding: AccountingPolicyBinding) -> AccountingPolicyBinding:
        with self._lock() as lock_info:
            from cortexroute.research.harness.locks import revalidate_lock_identity

            revalidate_lock_identity(lock_info)
            existing = self.load_policy_binding()
            if existing is not None:
                if existing.model_dump(mode="json") != binding.model_dump(mode="json"):
                    raise AccountingError(
                        "Accounting policy binding mismatch; "
                        "restart cannot replace authorized limits"
                    )
                if not self.path.exists():
                    raise AccountingError("Missing initialized ledger")
                return existing
            # No existing binding - initialize durably.
            atomic_write_json_safe(self.policy_binding_path, binding.model_dump(mode="json"))
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text_safe(self.path, "", overwrite=False)
            self.policy_binding = binding
            self._policy_binding_loaded = True
            self.bound_experiment_id = binding.experiment_id
            self.bound_limits = binding.to_limits()
            self._limits_bound = True
            return binding

    def require_authorized_binding(
        self, expected: AccountingPolicyBinding
    ) -> AccountingPolicyBinding:
        with self._lock() as lock_info:
            from cortexroute.research.harness.locks import revalidate_lock_identity

            revalidate_lock_identity(lock_info)
            existing = self.load_policy_binding()
            if existing is None:
                raise AccountingError(
                    "Missing accounting policy binding for initialized/authorized ledger"
                )
            if existing.model_dump(mode="json") != expected.model_dump(mode="json"):
                raise AccountingError("Accounting policy binding mismatch")
            return existing

    def _lock(self) -> AbstractContextManager[dict[str, Any] | None]:
        lock = self.lock_path or self.path.with_name(self.path.name + ".lock")
        return advisory_lock(
            lock, lock_name="accounting_ledger", exclusive=True, timeout_seconds=5.0
        )

    def _anchor_required_error(self, msg: str) -> AccountingError:
        return AccountingError(msg)

    def _verify_anchor_for_records(self, records: list[AccountingRecord]) -> None:
        if not self._require_anchor():
            return
        store = self.anchor_store
        if store is None:
            raise self._anchor_required_error("Missing anchor store configuration")
        policy = self.policy_binding or self.load_policy_binding()
        if policy is None:
            raise self._anchor_required_error("Missing policy binding for anchored ledger")
        result = store.verify(
            experiment_id=self.bound_experiment_id or policy.experiment_id,
            policy_binding_checksum=policy.checksum_sha256,
            ledger_path_ref=str(self.path),
            ledger_path=self.path,
            records=records,
            expected_trust_mode=None,
        )
        if not result.ok:
            raise self._anchor_required_error(
                f"Anchor verification failed: {result.code.value}: {result.message}"
            )

    def _advance_anchor(self, records: list[AccountingRecord]) -> None:
        if not self._require_anchor():
            return
        store = self.anchor_store
        if store is None:
            raise self._anchor_required_error("Missing anchor store configuration")
        from cortexroute.research.harness.integrity import (
            LedgerIntegrityAnchor,
            compute_ledger_head,
        )

        policy = self.policy_binding or self.load_policy_binding()
        if policy is None:
            raise self._anchor_required_error("Missing policy binding for anchored ledger")
        prev = store.load()
        head = compute_ledger_head(records, ledger_path=self.path)
        anchor = LedgerIntegrityAnchor.build(
            anchor_id=f"anchor-{(prev.anchor_seq + 1) if prev else 1:06d}",
            experiment_id=self.bound_experiment_id or policy.experiment_id,
            ledger_path_ref=str(self.path),
            policy_binding_checksum=policy.checksum_sha256,
            ledger_sha256=head.ledger_sha256,
            record_count=head.record_count,
            last_seq=head.last_seq,
            last_record_checksum=head.last_record_checksum,
            last_transaction_id=head.last_transaction_id,
            anchor_seq=(prev.anchor_seq + 1) if prev else 1,
            previous_anchor_checksum=prev.checksum_sha256 if prev else None,
            created_at_utc=records[-1].created_at_utc if records else datetime.now(UTC),
            trust_mode=self.integrity_mode,
        )
        try:
            store.save(anchor)
            # verify after save
            saved = store.load()
            if saved is None:
                raise self._anchor_required_error(
                    "Anchor advancement uncertain: anchor missing after save"
                )
            self._verify_anchor_for_records(records)
        except AccountingError:
            raise
        except Exception as exc:
            raise self._anchor_required_error(
                f"Anchor advancement failed/uncertain: {exc}"
            ) from exc

    def initialize_integrity(
        self,
        *,
        binding: AccountingPolicyBinding,
        anchor_path: Path,
        integrity_mode: str = "local_external_limited",
        operator_confirmation: str,
        confirmation_token: str = "I_CONFIRM_INTEGRITY_INITIALIZATION",
    ) -> Any:
        """Explicitly initialize/migrate integrity anchor. Never automatic.

        Migration from legacy unanchored to anchored establishes a new integrity
        baseline; it does not retrospectively prove historical completeness.
        """
        if operator_confirmation != confirmation_token:
            raise AccountingError("Explicit integrity initialization confirmation required")
        with self._lock() as lock_info:
            from cortexroute.research.harness.locks import revalidate_lock_identity

            revalidate_lock_identity(lock_info)
            existing_policy = self.load_policy_binding()
            if existing_policy is None:
                raise AccountingError("Accounting policy binding must be initialized first")
            if existing_policy.model_dump(mode="json") != binding.model_dump(mode="json"):
                raise AccountingError("Accounting policy binding mismatch")
            if self.integrity_policy_path.exists() or self.integrity_policy is not None:
                raise AccountingError(
                    "Integrity policy already exists; missing anchor cannot be regenerated"
                )
            # Load and verify ledger records under current (legacy) state.
            recs = self.load()
            from cortexroute.research.harness.integrity import (
                LedgerIntegrityAnchor,
                LedgerIntegrityPolicy,
                compute_ledger_head,
            )

            head = compute_ledger_head(recs, ledger_path=self.path)
            now = recs[-1].created_at_utc if recs else datetime.now(UTC)
            anchor = LedgerIntegrityAnchor.build(
                anchor_id="anchor-000001",
                experiment_id=binding.experiment_id,
                ledger_path_ref=str(self.path),
                policy_binding_checksum=binding.checksum_sha256,
                ledger_sha256=head.ledger_sha256,
                record_count=head.record_count,
                last_seq=head.last_seq,
                last_record_checksum=head.last_record_checksum,
                last_transaction_id=head.last_transaction_id,
                anchor_seq=1,
                previous_anchor_checksum=None,
                created_at_utc=now,
                trust_mode=integrity_mode,
            )
            integrity_policy = LedgerIntegrityPolicy.build(
                experiment_id=binding.experiment_id,
                ledger_path_ref=str(self.path),
                anchor_path_ref=str(anchor_path),
                integrity_mode=integrity_mode,
                created_at_utc=now,
            )
            # Persist anchor first? No - bind policy and anchor together as explicit init.
            # Write anchor, then integrity policy. If interrupted, recovery must fail closed.
            self.anchor_path = anchor_path
            self.integrity_mode = integrity_mode
            store = self.anchor_store
            if store is None:
                raise AccountingError("Missing anchor store")
            store.save(anchor)
            atomic_write_json_safe(
                self.integrity_policy_path,
                integrity_policy.model_dump(mode="json"),
                overwrite=False,
            )
            self.integrity_policy = integrity_policy
            self._integrity_policy_loaded = True
            # verify
            self._verify_anchor_for_records(recs)
            return integrity_policy

    def is_initialized(self) -> bool:
        return self.policy_binding_path.exists()

    def initialize_authorized(self, binding: AccountingPolicyBinding) -> AccountingPolicyBinding:
        with self._lock() as lock_info:
            from cortexroute.research.harness.locks import revalidate_lock_identity

            revalidate_lock_identity(lock_info)
            existing = self.load_policy_binding()
            if existing is not None:
                if existing.model_dump(mode="json") != binding.model_dump(mode="json"):
                    raise AccountingError("Accounting policy binding mismatch on initialization")
                # already initialized; ensure ledger exists
                if not self.path.exists():
                    raise AccountingError("Missing initialized ledger")
                return existing
            # new initialization: write policy binding then create empty ledger if missing
            atomic_write_json_safe(self.policy_binding_path, binding.model_dump(mode="json"))
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text_safe(self.path, "", overwrite=False)
            self.policy_binding = binding
            self._policy_binding_loaded = True
            self.bound_experiment_id = binding.experiment_id
            self.bound_limits = binding.to_limits()
            self._limits_bound = True
            return binding

    def load(self) -> list[AccountingRecord]:
        if not self.path.exists():
            # If an authorized/persisted policy binding exists, missing ledger is fail-closed.
            if self.policy_binding_path.exists() or self.policy_binding is not None:
                raise AccountingError("Missing initialized ledger")
            return []
        records: list[AccountingRecord] = []
        try:
            raw = read_verified_bytes(self.path).decode("utf-8")
        except AccountingError:
            raise
        except Exception as exc:
            raise AccountingError(f"Unable to read ledger: {exc}") from exc
        for i, line in enumerate(raw.splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise AccountingError(f"Corrupted ledger line {i}") from exc
            try:
                rec = AccountingRecord.model_validate(payload)
            except Exception as exc:
                raise AccountingError(f"Invalid ledger record at line {i}: {exc}") from exc
            records.append(rec)
        self._validate_sequence(records)
        if not self._integrity_policy_loaded:
            try:
                self.load_integrity_policy()
            except AccountingError:
                raise
        if self._require_anchor():
            self._verify_anchor_for_records(records)
        return records

    def _validate_sequence(self, records: list[AccountingRecord]) -> None:
        seen_seq: set[int] = set()
        seen_tx: set[str] = set()
        reservation_obs: dict[str, str] = {}
        last = 0
        for rec in records:
            if rec.seq in seen_seq:
                raise AccountingError(f"Duplicate sequence number: {rec.seq}")
            if rec.transaction_id in seen_tx:
                raise AccountingError(f"Duplicate transaction id: {rec.transaction_id}")
            if rec.seq != last + 1:
                raise AccountingError("Non-monotonic or gapped sequence")
            prior_obs = reservation_obs.get(rec.reservation_id)
            if prior_obs is not None and prior_obs != rec.observation_key:
                raise AccountingError(
                    f"Duplicate reservation_id across observations: {rec.reservation_id}"
                )
            reservation_obs[rec.reservation_id] = rec.observation_key
            seen_seq.add(rec.seq)
            seen_tx.add(rec.transaction_id)
            last = rec.seq

    def latest_state_by_observation_key(
        self, records: list[AccountingRecord] | None = None
    ) -> dict[str, AttemptReservationState]:
        recs = records if records is not None else self.load()
        states: dict[str, AttemptReservationState] = {}
        for rec in recs:
            states[rec.observation_key] = rec.to_state
        return states

    def summary(self, records: list[AccountingRecord] | None = None) -> BudgetSummary:
        recs = records if records is not None else self.load()
        if not recs:
            return BudgetSummary(experiment_id="unknown")
        experiment_id = recs[0].experiment_id
        total_reserved = Decimal("0.000000")
        total_committed = Decimal("0.000000")
        total_actual = Decimal("0.000000")
        total_uncertain = Decimal("0.000000")
        local_compute = Decimal("0.000000")
        local_applicable = False
        per_model: dict[str, int] = {}
        total_requests = 0
        eval_requests = 0
        warmup_requests = 0
        uncertain = 0
        latest_by_obs = self.latest_state_by_observation_key(recs)
        # Count requests by first reservation record per observation key
        counted: set[str] = set()
        for rec in recs:
            if (
                rec.observation_key not in counted
                and rec.from_state is None
                and rec.to_state == AttemptReservationState.RESERVED
            ):
                counted.add(rec.observation_key)
                total_requests += 1
                per_model[rec.model_key] = per_model.get(rec.model_key, 0) + 1
                if rec.is_warmup:
                    warmup_requests += 1
                if rec.is_evaluation:
                    eval_requests += 1
        for rec in recs:
            total_reserved += Decimal(rec.reserved_cost_usd)
            total_committed += Decimal(rec.committed_estimated_cost_usd)
            if rec.actual_billed_cost_usd is not None:
                total_actual += Decimal(rec.actual_billed_cost_usd)
            local_compute += Decimal(rec.local_compute_cost_usd)
            local_applicable = local_applicable or rec.local_compute_cost_applicable
        for obs_key, state in latest_by_obs.items():
            if state == AttemptReservationState.UNCERTAIN:
                uncertain += 1
                # Uncertain monetary amount: sum reserved deltas for uncertain obs.
                obs_reserved = sum(
                    (Decimal(r.reserved_cost_usd) for r in recs if r.observation_key == obs_key),
                    Decimal("0.000000"),
                )
                total_uncertain += obs_reserved
        return BudgetSummary(
            experiment_id=experiment_id,
            total_reserved_usd=money_str(total_reserved),
            total_committed_estimated_usd=money_str(total_committed),
            total_actual_billed_usd=money_str(total_actual),
            total_uncertain_usd=money_str(total_uncertain),
            local_compute_cost_usd=money_str(local_compute),
            local_compute_cost_applicable=local_applicable,
            total_requests=total_requests,
            evaluation_requests=eval_requests,
            warmup_requests=warmup_requests,
            per_model_requests=per_model,
            uncertain_reservations=uncertain,
        )

    def _validate_append(
        self,
        recs: list[AccountingRecord],
        record: AccountingRecord,
        limits: AccountingLimits | None = None,
    ) -> None:
        expected_seq = (recs[-1].seq + 1) if recs else 1
        if record.seq != expected_seq:
            raise AccountingError(f"Expected seq {expected_seq}, got {record.seq}")
        if any(r.transaction_id == record.transaction_id for r in recs):
            raise AccountingError("Duplicate transaction id")
        latest = self.latest_state_by_observation_key(recs)
        if record.from_state is None:
            if record.observation_key in latest:
                raise AccountingError("Duplicate reservation for observation key")
            if record.to_state != AttemptReservationState.RESERVED:
                raise AccountingError("Initial record must be RESERVED")
        else:
            current = latest.get(record.observation_key)
            if current != record.from_state:
                raise AccountingError(
                    f"State transition mismatch: current={current}, from={record.from_state}"
                )
            allowed = LEGAL_TRANSITIONS.get(record.from_state, set())
            if record.to_state not in allowed:
                raise AccountingError("Illegal state transition")
        if (
            not record.cost_known
            and Decimal(record.reserved_cost_usd) <= 0
            and record.to_state == AttemptReservationState.RESERVED
        ):
            raise AccountingError("Unknown monetary cost cannot be treated as zero")
        if record.from_state is None and record.to_state == AttemptReservationState.RESERVED:
            if limits is None:
                raise AccountingError("Limits required for reservation append")
            summary = self.summary(recs)
            reserved_delta = Decimal(record.reserved_cost_usd)
            if reserved_delta > limits.per_request_cost_ceiling_usd:
                raise AccountingError("Per-request cost ceiling exceeded")
            if (
                Decimal(summary.total_reserved_usd) + reserved_delta
                > limits.aggregate_cost_ceiling_usd
            ):
                raise AccountingError("Aggregate cost ceiling exceeded")
            if summary.total_requests + 1 > limits.max_total_requests:
                raise AccountingError("Max total requests exceeded")
            model_count = summary.per_model_requests.get(record.model_key, 0)
            model_limit = limits.max_requests_per_model.get(record.model_key)
            if model_limit is not None and model_count + 1 > model_limit:
                raise AccountingError("Per-model request limit exceeded")
            if record.is_warmup and summary.warmup_requests + 1 > limits.max_warmup_requests:
                raise AccountingError("Max warmup requests exceeded")

    def append(self, record: AccountingRecord) -> None:
        self.append_checked(record, limits=None)

    def _append_validated_under_lock(
        self,
        recs: list[AccountingRecord],
        record: AccountingRecord,
        *,
        limits: AccountingLimits | None,
    ) -> None:
        self._validate_append(recs, record, limits=limits)
        self._verify_anchor_for_records(recs)
        append_jsonl_safe(self.path, record.model_dump(mode="json"))
        recs2 = [*recs, record]
        self._advance_anchor(recs2)

    def append_checked(
        self, record: AccountingRecord, *, limits: AccountingLimits | None = None
    ) -> None:
        with self._lock() as lock_info:
            from cortexroute.research.harness.locks import revalidate_lock_identity

            revalidate_lock_identity(lock_info)
            if not self._policy_binding_loaded:
                self.load_policy_binding()
            if (
                self.bound_experiment_id is not None
                and record.experiment_id != self.bound_experiment_id
            ):
                raise AccountingError("Record experiment_id does not match bound ledger experiment")
            effective_limits = limits
            if self._limits_bound:
                if self.bound_limits is None:
                    raise AccountingError("Ledger bound limits missing")
                if limits is not None and limits != self.bound_limits:
                    raise AccountingError(
                        "Accounting limits do not match bound authorization limits"
                    )
                effective_limits = self.bound_limits
            recs = self.load()
            if self.bound_experiment_id is None and recs:
                # bind to existing ledger experiment to prevent cross-experiment mixing
                self.bound_experiment_id = recs[0].experiment_id
            if (
                self.bound_experiment_id is not None
                and record.experiment_id != self.bound_experiment_id
            ):
                raise AccountingError("Record experiment_id does not match ledger experiment")
            self._append_validated_under_lock(recs, record, limits=effective_limits)
