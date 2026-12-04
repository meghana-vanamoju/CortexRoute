"""Versioned real empirical execution authorization (Stage 4B.2C.3).

Separate from mock authorizations. Legacy mock authorizations are not eligible.
No operational authorization artifact is created by code; tests use synthetic fixtures only.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.domain import ProviderName
from cortexroute.research.ids import record_checksum, validate_identifier, validate_sha256
from cortexroute.research.schemas.common import (
    FrozenDict,
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    deep_freeze,
    finite_decimal,
    utc_datetime,
)
from cortexroute.research.schemas.manifest import ExperimentManifest

REAL_OPERATOR_CONFIRMATION_TOKEN = "I_AUTHORIZE_THIS_EXACT_REAL_RUN"
REAL_AUTH_SCHEMA_VERSION = "4b2c3.real.v1"


class RealAuthorizationError(ValueError):
    pass


class RealProviderModelPin(ResearchStrictModel):
    provider: ProviderName
    model_key: str
    provider_model_id: str
    endpoint: str
    model_digest: str

    @field_validator("model_key", "provider_model_id")
    @classmethod
    def _id(cls, value: Any, info: Any) -> str:
        return bounded_text(value, info.field_name, min_length=1, max_length=256)

    @field_validator("endpoint")
    @classmethod
    def _endpoint(cls, value: Any) -> str:
        text = bounded_text(value, "endpoint", min_length=1, max_length=512)
        if not (text.startswith("http://") or text.startswith("https://")):
            raise ValueError("endpoint must be http/https")
        return text

    @field_validator("model_digest")
    @classmethod
    def _digest(cls, value: Any) -> str:
        text = bounded_text(value, "model_digest", min_length=1, max_length=256)
        # Accept sha256:... or hex-like digest forms; strict enough for offline validation.
        if " " in text:
            raise ValueError("model_digest must not contain whitespace")
        return text

    @model_validator(mode="after")
    def _pair(self) -> RealProviderModelPin:
        prefix = f"{self.provider.value}/"
        if not self.model_key.startswith(prefix):
            raise ValueError("model_key must start with provider prefix")
        return self


class ResearchRealExecutionAuthorization(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    real_auth_version: str = REAL_AUTH_SCHEMA_VERSION
    approval_id: str
    approved_at_utc: datetime
    expires_at_utc: datetime
    approver: str
    operator_confirmation: str
    experiment_id: str
    manifest_sha256: str
    binding_sha256: str
    query_dataset_sha256: str
    annotation_dataset_sha256: str
    validation_report_sha256: str
    allowed_provider_model_pairs: tuple[RealProviderModelPin, ...] = Field(min_length=1)
    allowed_endpoints: tuple[str, ...] = Field(min_length=1)
    endpoint_model_digests: dict[str, str] = Field(default_factory=dict)
    configured_repetitions: int = Field(ge=1, le=10)
    configured_warmup_requests: int = Field(ge=0, le=100)
    request_ordering: tuple[str, ...] = Field(min_length=1)
    max_total_requests: int = Field(ge=1, le=10_000)
    max_requests_per_model: dict[str, int] = Field(default_factory=dict)
    per_request_cost_ceiling_usd: str
    aggregate_cost_ceiling_usd: str
    financial_bounds_applicable: bool = False
    resource_policy_ref: str
    resource_min_available_ram_bytes: int = Field(ge=1)
    resource_max_swap_growth_bytes: int = Field(ge=0)
    resource_local_concurrency: int = Field(ge=1, le=1)
    timeout_seconds: float = Field(gt=0, le=600)
    max_context_tokens: int = Field(ge=1, le=131072)
    max_output_tokens: int = Field(ge=1, le=4096)
    approved_evidence_root: str
    accounting_policy_sha256: str
    required_integrity_mode: str
    integrity_trust_acceptance: str
    runner_code_identity: str
    runner_config_identity: str
    execution_scope: str
    no_retries: bool = True
    no_fallback: bool = True
    allow_real_execution: bool = True
    mock_execution_only: bool = False

    @field_validator(
        "approval_id",
        "approver",
        "experiment_id",
        "resource_policy_ref",
        "required_integrity_mode",
        "integrity_trust_acceptance",
        "runner_code_identity",
        "runner_config_identity",
        "execution_scope",
        "real_auth_version",
    )
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("operator_confirmation")
    @classmethod
    def _confirmation(cls, value: Any) -> str:
        text = bounded_text(value, "operator_confirmation", min_length=1, max_length=128)
        if text != REAL_OPERATOR_CONFIRMATION_TOKEN:
            raise ValueError(
                "operator_confirmation must be exact real-execution confirmation token"
            )
        return text

    @field_validator(
        "manifest_sha256",
        "binding_sha256",
        "query_dataset_sha256",
        "annotation_dataset_sha256",
        "validation_report_sha256",
        "accounting_policy_sha256",
    )
    @classmethod
    def _sha(cls, value: Any, info: Any) -> str:
        return validate_sha256(value, info.field_name)

    @field_validator("approved_at_utc", "expires_at_utc")
    @classmethod
    def _ts(cls, value: Any, info: Any) -> datetime:
        return utc_datetime(value, info.field_name)

    @field_validator("approved_evidence_root")
    @classmethod
    def _root(cls, value: Any) -> str:
        text = bounded_text(value, "approved_evidence_root", min_length=1, max_length=1024)
        p = Path(text)
        if not p.is_absolute():
            raise ValueError("approved_evidence_root must be absolute")
        return str(p)

    @field_validator("per_request_cost_ceiling_usd", "aggregate_cost_ceiling_usd")
    @classmethod
    def _cost(cls, value: Any, info: Any) -> str:
        amount = finite_decimal(value, info.field_name)
        return format(amount, "f")

    @field_validator("max_requests_per_model")
    @classmethod
    def _max_per_model(cls, value: Any) -> dict[str, int]:
        if not isinstance(value, dict):
            raise ValueError("max_requests_per_model must be a mapping")
        out: dict[str, int] = {}
        for k, v in value.items():
            key = bounded_text(k, "max_requests_per_model.key", min_length=1, max_length=128)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError("max_requests_per_model values must be positive integers")
            out[key] = v
        return FrozenDict(out)

    @field_validator("endpoint_model_digests")
    @classmethod
    def _endpoint_model_digests(cls, value: Any) -> dict[str, str]:
        if not isinstance(value, dict):
            raise ValueError("endpoint_model_digests must be a mapping")
        out: dict[str, str] = {}
        for k, v in value.items():
            key = bounded_text(k, "endpoint_model_digests.key", min_length=1, max_length=512)
            val = bounded_text(v, "endpoint_model_digests.value", min_length=1, max_length=256)
            out[key] = val
        return FrozenDict(out)

    @field_validator("allowed_endpoints", "request_ordering")
    @classmethod
    def _str_tuple(cls, value: Any, info: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence")
        items = [bounded_text(v, info.field_name, min_length=1, max_length=512) for v in value]
        if len(set(items)) != len(items):
            raise ValueError(f"{info.field_name} must be unique")
        return tuple(items)

    @field_validator(
        "no_retries",
        "no_fallback",
        "allow_real_execution",
        "mock_execution_only",
        "financial_bounds_applicable",
    )
    @classmethod
    def _bools(cls, value: Any, info: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be boolean")
        return value

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> ResearchRealExecutionAuthorization:
        object.__setattr__(self, "max_requests_per_model", deep_freeze(self.max_requests_per_model))
        object.__setattr__(self, "endpoint_model_digests", deep_freeze(self.endpoint_model_digests))
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.expires_at_utc <= self.approved_at_utc:
            raise ValueError("expires_at_utc must be after approved_at_utc")
        if not self.allow_real_execution:
            raise ValueError("real authorization must set allow_real_execution=True")
        if self.mock_execution_only:
            raise ValueError("real authorization cannot set mock_execution_only=True")
        if not self.no_retries:
            raise ValueError("no_retries must be true")
        if not self.no_fallback:
            raise ValueError("no_fallback must be true")
        if self.resource_local_concurrency != 1:
            raise ValueError("resource_local_concurrency must be 1")
        per_req = Decimal(self.per_request_cost_ceiling_usd)
        agg = Decimal(self.aggregate_cost_ceiling_usd)
        if per_req > agg:
            raise ValueError(
                "per_request_cost_ceiling_usd cannot exceed aggregate_cost_ceiling_usd"
            )
        pair_models = [p.model_key for p in self.allowed_provider_model_pairs]
        if len(set(pair_models)) != len(pair_models):
            raise ValueError("allowed_provider_model_pairs model keys must be unique")
        allowed_endpoints = set(self.allowed_endpoints)
        for pin in self.allowed_provider_model_pairs:
            if pin.endpoint not in allowed_endpoints:
                raise ValueError("pin endpoint must be in allowed_endpoints")
            expected_digest = self.endpoint_model_digests.get(pin.endpoint)
            if expected_digest is None:
                raise ValueError("endpoint_model_digests missing endpoint pin")
            if expected_digest != pin.model_digest:
                raise ValueError("endpoint_model_digests mismatch for endpoint")
        for model_key, limit in self.max_requests_per_model.items():
            if model_key not in pair_models:
                raise ValueError("max_requests_per_model contains unapproved model")
            if limit > self.max_total_requests:
                raise ValueError("max_requests_per_model cannot exceed max_total_requests")
        if self.integrity_trust_acceptance.strip() == "":
            raise ValueError("integrity_trust_acceptance required")
        dumped = self.model_dump(mode="json")
        expected = record_checksum(dumped)
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> ResearchRealExecutionAuthorization:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)

    def canonical_non_circular_identity_sha256(self) -> str:
        """Stable identity excluding checksum and accounting_policy_sha256."""
        dumped = self.model_dump(mode="json")
        dumped.pop("checksum_sha256", None)
        dumped.pop("accounting_policy_sha256", None)
        from cortexroute.research.ids import sha256_hex

        return sha256_hex(dumped)


def validate_real_authorization_for_manifest(
    auth: ResearchRealExecutionAuthorization,
    manifest: ExperimentManifest,
    *,
    binding_sha256: str,
    query_dataset_sha256: str,
    annotation_dataset_sha256: str,
    validation_report_sha256: str,
    accounting_policy_sha256: str,
    approved_evidence_root: Path,
    now_utc: datetime | None = None,
) -> None:
    now = now_utc or datetime.now(UTC)
    if now.tzinfo is None:
        raise RealAuthorizationError("now_utc must be timezone-aware")
    if now < auth.approved_at_utc:
        raise RealAuthorizationError("Authorization is not yet valid")
    if now >= auth.expires_at_utc:
        raise RealAuthorizationError("Authorization is expired")
    if auth.manifest_sha256 != manifest.checksum_sha256:
        raise RealAuthorizationError("Manifest checksum mismatch")
    if auth.binding_sha256 != validate_sha256(binding_sha256, "binding_sha256"):
        raise RealAuthorizationError("Binding checksum mismatch")
    if auth.query_dataset_sha256 != validate_sha256(query_dataset_sha256, "query_dataset_sha256"):
        raise RealAuthorizationError("Query dataset checksum mismatch")
    if auth.annotation_dataset_sha256 != validate_sha256(
        annotation_dataset_sha256, "annotation_dataset_sha256"
    ):
        raise RealAuthorizationError("Annotation dataset checksum mismatch")
    if auth.validation_report_sha256 != validate_sha256(
        validation_report_sha256, "validation_report_sha256"
    ):
        raise RealAuthorizationError("Validation report checksum mismatch")
    if auth.accounting_policy_sha256 != validate_sha256(
        accounting_policy_sha256, "accounting_policy_sha256"
    ):
        raise RealAuthorizationError(
            f"Accounting policy checksum mismatch: auth={auth.accounting_policy_sha256} expected={accounting_policy_sha256}"  # noqa: E501
        )
    if Path(auth.approved_evidence_root) != approved_evidence_root.resolve():
        raise RealAuthorizationError("approved_evidence_root mismatch")
    if auth.experiment_id != manifest.experiment_id:
        raise RealAuthorizationError("experiment_id mismatch")
