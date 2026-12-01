"""Typed execution requests, normalized responses, failures, and telemetry facts."""

from __future__ import annotations

import re
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cortexroute.domain.models import EvidenceSource as EvidenceSource
from cortexroute.domain.models import ProviderName

_MODEL_KEY = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,127}$")
_PROVIDER_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,191}$")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:/-]{1,160}$")
_ROUTING_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PROVIDER_LABEL = re.compile(r"^[A-Z][A-Za-z0-9]*(?: [A-Z][A-Za-z0-9]*)*$")
_GENERIC_MESSAGE = re.compile(r"^[A-Za-z][A-Za-z0-9 ._-]{0,199}$")
_SENSITIVE_MESSAGE = re.compile(
    r"(?i)\b(?:bearer|api[_-]?key|secret|token|payload|password|authorization)\b|sk-|[?/=]"
)


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class FailureCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    MISSING_CREDENTIAL = "missing_credential"
    INVALID_CREDENTIAL = "invalid_credential"
    PERMISSION_DENIED = "permission_denied"
    UNSUPPORTED_PROVIDER = "unsupported_provider"
    UNKNOWN_MODEL = "unknown_model"
    POLICY_REJECTION = "policy_rejection"
    COST_LIMIT_REJECTION = "cost_limit_rejection"
    RATE_LIMITING = "rate_limiting"
    QUOTA_EXHAUSTION = "quota_exhaustion"
    TIMEOUT = "timeout"
    CONNECTION_FAILURE = "connection_failure"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    CONTENT_REJECTION = "content_rejection"
    INVALID_RESPONSE = "invalid_response"
    SERVED_MODEL_MISMATCH = "served_model_mismatch"
    CANCELLATION = "cancellation"
    INTERNAL_ADAPTER_ERROR = "internal_adapter_error"
    UNKNOWN_PROVIDER_ERROR = "unknown_provider_error"


class Retryability(StrEnum):
    RETRYABLE = "retryable"
    NOT_RETRYABLE = "not_retryable"
    UNKNOWN = "unknown"


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    SAFETY = "safety"
    UNKNOWN = "unknown"


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        populate_by_name=True,
    )


def _bounded_text(value: Any, field: str, maximum: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip()
    if not text or len(text) > maximum:
        raise ValueError(f"{field} has invalid length")
    if any(ord(char) < 32 and char not in "\n\t" for char in text):
        raise ValueError(f"{field} contains control characters")
    return text


def _identifier(value: Any, field: str, pattern: re.Pattern[str], maximum: int = 256) -> str:
    text = _bounded_text(value, field, maximum)
    if not pattern.fullmatch(text):
        raise ValueError(f"{field} is not a valid identifier")
    return text


class ConversationMessage(_StrictFrozenModel):
    """A bounded chat message; content is never emitted to logs or telemetry."""

    role: MessageRole
    content: str = Field(min_length=1, max_length=20_000)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("content must be a string")
        if any(ord(char) < 32 and char not in "\n\t" for char in value):
            raise ValueError("content contains control characters")
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class ExecutionRequest(_StrictFrozenModel):
    """Explicit, bounded text-generation request independent of any provider SDK."""

    request_id: str
    model_key: str
    messages: tuple[ConversationMessage, ...]
    temperature: float = 0.0
    max_output_tokens: int = Field(default=512, ge=1, le=32_768)
    context_limit: int | None = Field(default=2048, ge=1, le=131072)
    evidence_source: EvidenceSource = EvidenceSource.SIMULATED

    @field_validator("request_id")
    @classmethod
    def _validate_request_id(cls, value: Any) -> str:
        return _identifier(value, "request_id", _REQUEST_ID)

    @field_validator("model_key")
    @classmethod
    def _validate_model_key(cls, value: Any) -> str:
        return _identifier(value, "model_key", _MODEL_KEY)

    @field_validator("messages")
    @classmethod
    def _validate_messages(cls, value: Any) -> tuple[ConversationMessage, ...]:
        if not isinstance(value, (tuple, list)) or not 1 <= len(value) <= 64:
            raise ValueError("messages must contain between 1 and 64 entries")
        return tuple(value)

    @field_validator("temperature")
    @classmethod
    def _validate_temperature(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("temperature must be a number")
        number = float(value)
        if not 0.0 <= number <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        return number

    @model_validator(mode="after")
    def _validate_message_roles(self) -> ExecutionRequest:
        if self.messages[-1].role != MessageRole.USER:
            raise ValueError("final message must have the user role")
        if sum(1 for message in self.messages if message.role == MessageRole.SYSTEM) > 1:
            raise ValueError("at most one system message is supported")
        return self


class TokenUsage(_StrictFrozenModel):
    """Optional provider token counts; absent values stay None."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)


class ProviderRoutingMetadata(_StrictFrozenModel):
    """Allowlisted routing facts; no raw metadata, timing, or cost fields."""

    attempt: int | None = Field(default=None, ge=1, le=100)
    region: str | None = None
    selected_provider: str | None = None
    selected_endpoint_model: str | None = None
    available_endpoint_count: int | None = Field(default=None, ge=0, le=10_000)

    @field_validator("region")
    @classmethod
    def _validate_region(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = _bounded_text(value, "routing_label", 64)
        if not _ROUTING_LABEL.fullmatch(text):
            raise ValueError("routing_label is not a valid label")
        return text

    @field_validator("selected_provider")
    @classmethod
    def _validate_selected_provider(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = _bounded_text(value, "provider_label", 64)
        if not _PROVIDER_LABEL.fullmatch(text):
            raise ValueError("provider_label is not a valid label")
        return text

    @field_validator("selected_endpoint_model")
    @classmethod
    def _validate_endpoint_model(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _identifier(value, "selected_endpoint_model", _PROVIDER_MODEL_ID)


class ProviderIdentity(_StrictFrozenModel):
    """Provider-reported identity fields, kept separate from CortexRoute IDs."""

    provider: ProviderName
    requested_model_id: str
    served_model_id: str | None = None
    resolved_model_revision: str | None = None
    provider_request_id: str | None = None

    @field_validator("requested_model_id")
    @classmethod
    def _validate_requested_model(cls, value: Any) -> str:
        return _identifier(value, "requested_model_id", _PROVIDER_MODEL_ID)

    @field_validator("served_model_id", "resolved_model_revision", "provider_request_id")
    @classmethod
    def _validate_optional_identifier(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _identifier(value, "optional_identifier", _IDENTIFIER)


class ProviderTiming(_StrictFrozenModel):
    """Actual software timing and explicitly labelled provider timing."""

    software_duration_ms: float = Field(ge=0.0)
    provider_reported_total_ms: float | None = Field(default=None, ge=0.0)
    provider_reported_prompt_ms: float | None = Field(default=None, ge=0.0)
    provider_reported_completion_ms: float | None = Field(default=None, ge=0.0)
    provider_reported_load_ms: float | None = Field(default=None, ge=0.0)
    provider_reported_eval_ms: float | None = Field(default=None, ge=0.0)
    synthetic_provider_latency_ms: float | None = Field(default=None, ge=0.0)

    @field_validator(
        "software_duration_ms",
        "provider_reported_total_ms",
        "provider_reported_prompt_ms",
        "provider_reported_completion_ms",
        "provider_reported_load_ms",
        "provider_reported_eval_ms",
        "synthetic_provider_latency_ms",
    )
    @classmethod
    def _validate_finite(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("timing value must be a number")
        number = float(value)
        if number < 0 or number != number or number in (float("inf"), float("-inf")):
            raise ValueError("timing value must be finite and non-negative")
        return number


class CostEstimate(_StrictFrozenModel):
    """Precise monetary value with an explicit evidence source."""

    amount: Decimal = Field(ge=0)
    currency: Literal["USD"] = "USD"
    source: Literal["synthetic", "estimated", "provider-reported"]
    basis: str = Field(min_length=1, max_length=120)

    @field_validator("basis")
    @classmethod
    def _validate_basis(cls, value: Any) -> str:
        return _bounded_text(value, "basis", 120)

    @field_validator("amount")
    @classmethod
    def _validate_amount(cls, value: Any) -> Decimal:
        if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
            raise ValueError("amount must be a precise decimal value")
        try:
            amount = Decimal(value)
        except (ArithmeticError, TypeError, ValueError):
            raise ValueError("amount must be a valid decimal value") from None
        if not amount.is_finite() or amount < 0:
            raise ValueError("amount must be finite and non-negative")
        exponent = amount.as_tuple().exponent
        if isinstance(exponent, int) and abs(exponent) > 6:
            raise ValueError("amount has excessive precision")
        return amount


class NormalizedResponse(_StrictFrozenModel):
    """Provider-neutral successful output; no raw provider object is exposed."""

    text: str = Field(min_length=1, max_length=32_000)
    identity: ProviderIdentity
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: FinishReason = FinishReason.UNKNOWN
    timing: ProviderTiming
    evidence_source: EvidenceSource = EvidenceSource.PROVIDER_REPORTED
    synthetic_cost: CostEstimate | None = None
    routing_metadata: ProviderRoutingMetadata | None = None

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("text must not be blank")
        if any(ord(char) < 32 and char not in "\n\t" for char in value):
            raise ValueError("text contains control characters")
        return value


class NormalizedError(_StrictFrozenModel):
    """Sanitized failure with retryability retained for future orchestration."""

    code: FailureCode
    retryability: Retryability
    message: str
    status_code: int | None = Field(default=None, ge=100, le=599)
    provider_request_id: str | None = None
    evidence_source: EvidenceSource = EvidenceSource.UNKNOWN

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: Any) -> str:
        text = _bounded_text(value, "message", 200)
        if not _GENERIC_MESSAGE.fullmatch(text) or _SENSITIVE_MESSAGE.search(text):
            raise ValueError("message must be a generic sanitized message")
        return text

    @field_validator("provider_request_id")
    @classmethod
    def _validate_provider_request_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _identifier(value, "provider_request_id", _IDENTIFIER)

    @model_validator(mode="after")
    def _validate_status_code(self) -> NormalizedError:
        if self.status_code is None and self.provider_request_id is None:
            return self
        return self


class ExecutionOutcome(_StrictFrozenModel):
    """Internal result envelope for the execution manager."""

    request_id: str
    status: Literal["success", "failure"]
    response: NormalizedResponse | None = None
    error: NormalizedError | None = None
    provider: ProviderName | None = None
    model_key: str | None = None

    @model_validator(mode="after")
    def _validate_outcome(self) -> ExecutionOutcome:
        if self.status == "success" and (self.response is None or self.error is not None):
            raise ValueError("success outcome requires a response and no error")
        if self.status == "failure" and (self.error is None or self.response is not None):
            raise ValueError("failure outcome requires an error and no response")
        return self
