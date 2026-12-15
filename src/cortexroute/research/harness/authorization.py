"""Invocation-scoped research execution authorization (Stage 4B.2A).

This is an operational authorization mechanism, not cryptographic identity
verification or protection against a malicious local administrator.
Credentials, environment variables, CLI flags, and manifest flags alone must
not authorize execution.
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

OPERATOR_CONFIRMATION_TOKEN = "I_AUTHORIZE_THIS_EXACT_RUN"


class AuthorizationError(ValueError):
    """Raised when research authorization is missing, invalid, or out of scope."""


class AuthorizedProviderModelPair(ResearchStrictModel):
    provider: ProviderName
    model_key: str

    @field_validator("model_key")
    @classmethod
    def _model_key(cls, value: Any) -> str:
        return bounded_text(value, "model_key", min_length=1, max_length=128)

    @model_validator(mode="after")
    def _validate_pair(self) -> AuthorizedProviderModelPair:
        prefix = f"{self.provider.value}/"
        if not self.model_key.startswith(prefix):
            raise ValueError("model_key must start with provider prefix")
        return self


class ResearchExecutionAuthorization(HashedRecord):
    """Strict, immutable, versioned invocation-scoped authorization.

    Example records are non-operational test fixtures only.
    """

    schema_version: SchemaVersion = SchemaVersion.V1_0
    approval_id: str
    approved_at_utc: datetime
    expires_at_utc: datetime
    approver: str
    operator_confirmation: str
    manifest_sha256: str
    binding_sha256: str
    query_dataset_sha256: str
    annotation_dataset_sha256: str
    allowed_provider_model_pairs: tuple[AuthorizedProviderModelPair, ...] = Field(min_length=1)
    approved_evidence_root: str
    max_total_requests: int = Field(ge=1, le=10_000)
    max_requests_per_model: dict[str, int] = Field(default_factory=dict)
    max_input_chars: int = Field(ge=1, le=100_000)
    max_output_tokens: int = Field(ge=1, le=4096)
    per_request_cost_ceiling_usd: str
    aggregate_cost_ceiling_usd: str
    approved_warmup_requests: int = Field(ge=0, le=100)
    execution_scope: str
    allow_real_execution: bool = False
    mock_execution_only: bool = True
    # Affirmative mock authorization: must be explicitly set True for runner execution.
    # Default False is insufficient. Excluded from legacy checksum compat via validator.
    mock_execution_authorized: bool = False

    @field_validator("approval_id", "approver", "execution_scope")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator("operator_confirmation")
    @classmethod
    def _confirmation(cls, value: Any) -> str:
        text = bounded_text(value, "operator_confirmation", min_length=1, max_length=128)
        if text != OPERATOR_CONFIRMATION_TOKEN:
            raise ValueError("operator_confirmation must be explicit exact confirmation token")
        return text

    @field_validator(
        "manifest_sha256",
        "binding_sha256",
        "query_dataset_sha256",
        "annotation_dataset_sha256",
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

    @field_validator("allow_real_execution", "mock_execution_only")
    @classmethod
    def _bool_flags(cls, value: Any, info: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be boolean")
        return value

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> ResearchExecutionAuthorization:
        object.__setattr__(self, "max_requests_per_model", deep_freeze(self.max_requests_per_model))
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.expires_at_utc <= self.approved_at_utc:
            raise ValueError("expires_at_utc must be after approved_at_utc")
        if self.allow_real_execution and self.mock_execution_only:
            raise ValueError("allow_real_execution cannot be combined with mock_execution_only")
        if self.allow_real_execution:
            raise ValueError("real execution authorizations are not supported")
        per_req = Decimal(self.per_request_cost_ceiling_usd)
        agg = Decimal(self.aggregate_cost_ceiling_usd)
        if per_req > agg:
            raise ValueError(
                "per_request_cost_ceiling_usd cannot exceed aggregate_cost_ceiling_usd"
            )
        pair_models = [p.model_key for p in self.allowed_provider_model_pairs]
        if len(set(pair_models)) != len(pair_models):
            raise ValueError("allowed_provider_model_pairs model keys must be unique")
        for model_key, limit in self.max_requests_per_model.items():
            if model_key not in pair_models:
                raise ValueError("max_requests_per_model contains unapproved model")
            if limit > self.max_total_requests:
                raise ValueError("max_requests_per_model cannot exceed max_total_requests")
        dumped = self.model_dump(mode="json")
        expected = record_checksum(dumped)
        if self.checksum_sha256 != expected:
            # Legacy compat: records created before mock_execution_authorized existed.
            legacy = {k: v for k, v in dumped.items() if k != "mock_execution_authorized"}
            legacy_expected = record_checksum(legacy)
            if self.checksum_sha256 != legacy_expected:
                raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> ResearchExecutionAuthorization:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)


def validate_authorization_for_manifest(
    auth: ResearchExecutionAuthorization,
    manifest: ExperimentManifest,
    *,
    binding_sha256: str,
    query_dataset_sha256: str,
    annotation_dataset_sha256: str,
    approved_evidence_root: Path,
    now_utc: datetime | None = None,
) -> None:
    now = now_utc or datetime.now(UTC)
    if now.tzinfo is None:
        raise AuthorizationError("now_utc must be timezone-aware")
    if now < auth.approved_at_utc:
        raise AuthorizationError("Authorization is not yet valid")
    if now >= auth.expires_at_utc:
        raise AuthorizationError("Authorization is expired")
    if auth.manifest_sha256 != manifest.checksum_sha256:
        raise AuthorizationError("Manifest checksum mismatch")
    if auth.binding_sha256 != validate_sha256(binding_sha256, "binding_sha256"):
        raise AuthorizationError("Binding checksum mismatch")
    if auth.query_dataset_sha256 != validate_sha256(query_dataset_sha256, "query_dataset_sha256"):
        raise AuthorizationError("Query dataset checksum mismatch")
    if auth.annotation_dataset_sha256 != validate_sha256(
        annotation_dataset_sha256, "annotation_dataset_sha256"
    ):
        raise AuthorizationError("Annotation dataset checksum mismatch")

    approved_root = Path(auth.approved_evidence_root).resolve(strict=False)
    actual_root = approved_evidence_root.resolve(strict=False)
    if approved_root != actual_root:
        raise AuthorizationError("Approved evidence root mismatch")

    manifest_pairs = {
        (p.value, m)
        for p in manifest.allowed_providers
        for m in manifest.allowed_models
        if m.startswith(f"{p.value}/")
    }
    auth_pairs = {(p.provider.value, p.model_key) for p in auth.allowed_provider_model_pairs}
    # Auth pairs must be subset of manifest pairs authorized for run scope.
    for pair in auth_pairs:
        if pair not in manifest_pairs:
            raise AuthorizationError(f"Invalid or unapproved provider/model pair: {pair}")

    if auth.max_total_requests > manifest.limits.max_requests:
        raise AuthorizationError("Authorization max_total_requests exceeds manifest limit")
    max_input_chars = getattr(auth, "max_input_chars", None)
    if max_input_chars is not None and max_input_chars > manifest.limits.max_input_chars:
        raise AuthorizationError("Authorization max_input_chars exceeds manifest limit")
    if auth.max_output_tokens > manifest.limits.max_output_tokens:
        raise AuthorizationError("Authorization max_output_tokens exceeds manifest limit")

    manifest_per_req = Decimal(manifest.limits.max_estimated_cost_usd_per_request)
    manifest_agg = Decimal(manifest.limits.max_estimated_cost_usd_aggregate)
    auth_per_req = Decimal(auth.per_request_cost_ceiling_usd)
    auth_agg = Decimal(auth.aggregate_cost_ceiling_usd)
    if auth_per_req > manifest_per_req:
        raise AuthorizationError("Authorization per-request cost ceiling exceeds manifest limit")
    if auth_agg > manifest_agg:
        raise AuthorizationError("Authorization aggregate cost ceiling exceeds manifest limit")
    if auth_per_req > auth_agg:
        raise AuthorizationError("Invalid budget limits")

    for model_key, limit in auth.max_requests_per_model.items():
        manifest_limit = manifest.limits.max_requests_per_model.get(model_key)
        if manifest_limit is not None and limit > manifest_limit:
            raise AuthorizationError("Authorization per-model limit exceeds manifest limit")

    approved_warmups = getattr(auth, "approved_warmup_requests", None)
    if approved_warmups is None:
        approved_warmups = getattr(auth, "configured_warmup_requests", 0)
    if (approved_warmups or 0) > 0:
        # Warm-ups must be explicitly allowed and within total request budget.
        if "warmup" not in auth.execution_scope.lower():
            raise AuthorizationError("Unapproved warm-up requests")
        if (approved_warmups or 0) > auth.max_total_requests:
            raise AuthorizationError("Warm-up requests exceed max_total_requests")

    if not auth.operator_confirmation:
        raise AuthorizationError("Missing explicit operator confirmation")
