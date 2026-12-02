"""Shared, value-free failure construction for provider adapters."""

from __future__ import annotations

from cortexroute.domain import (
    DomainError,
    EvidenceSource,
    FailureCode,
    NormalizedError,
    Retryability,
)


class ProviderInvocationError(RuntimeError):
    """Sanitized adapter failure carrying a normalized error only."""

    def __init__(self, error: NormalizedError) -> None:
        self.error = error
        super().__init__(error.message)


_SAFE_MESSAGES: dict[FailureCode, str] = {
    FailureCode.INVALID_REQUEST: "Request could not be processed.",
    FailureCode.MISSING_CREDENTIAL: "Provider credential is unavailable.",
    FailureCode.INVALID_CREDENTIAL: "Provider credential was rejected.",
    FailureCode.PERMISSION_DENIED: "Provider access is not permitted.",
    FailureCode.UNSUPPORTED_PROVIDER: "Provider is not supported.",
    FailureCode.UNKNOWN_MODEL: "Requested model is unavailable.",
    FailureCode.POLICY_REJECTION: "Execution policy rejected the request.",
    FailureCode.COST_LIMIT_REJECTION: "Cost policy rejected the request.",
    FailureCode.RATE_LIMITING: "Provider rate limit was reached.",
    FailureCode.QUOTA_EXHAUSTION: "Provider quota was exhausted.",
    FailureCode.TIMEOUT: "Provider request timed out.",
    FailureCode.CONNECTION_FAILURE: "Provider connection failed.",
    FailureCode.PROVIDER_UNAVAILABLE: "Provider is unavailable.",
    FailureCode.CONTENT_REJECTION: "Provider rejected the content.",
    FailureCode.INVALID_RESPONSE: "Provider response was invalid.",
    FailureCode.SERVED_MODEL_MISMATCH: "Served model did not match the request.",
    FailureCode.CANCELLATION: "Execution was cancelled.",
    FailureCode.INTERNAL_ADAPTER_ERROR: "Adapter failed internally.",
    FailureCode.UNKNOWN_PROVIDER_ERROR: "Provider returned an unclassified error.",
}

_RETRYABLE = frozenset(
    {
        FailureCode.RATE_LIMITING,
        FailureCode.CONNECTION_FAILURE,
        FailureCode.PROVIDER_UNAVAILABLE,
        FailureCode.TIMEOUT,
    }
)

_NOT_RETRYABLE = frozenset(
    {
        FailureCode.INVALID_REQUEST,
        FailureCode.MISSING_CREDENTIAL,
        FailureCode.INVALID_CREDENTIAL,
        FailureCode.PERMISSION_DENIED,
        FailureCode.UNSUPPORTED_PROVIDER,
        FailureCode.UNKNOWN_MODEL,
        FailureCode.POLICY_REJECTION,
        FailureCode.COST_LIMIT_REJECTION,
        FailureCode.QUOTA_EXHAUSTION,
        FailureCode.CONTENT_REJECTION,
        FailureCode.INVALID_RESPONSE,
        FailureCode.SERVED_MODEL_MISMATCH,
        FailureCode.CANCELLATION,
        FailureCode.INTERNAL_ADAPTER_ERROR,
    }
)


def retryability_for(code: FailureCode) -> Retryability:
    """Return retryability metadata without initiating retries."""

    if code in _RETRYABLE:
        return Retryability.RETRYABLE
    if code in _NOT_RETRYABLE:
        return Retryability.NOT_RETRYABLE
    return Retryability.UNKNOWN


def build_error(
    code: FailureCode,
    *,
    status_code: int | None = None,
    provider_request_id: str | None = None,
    evidence_source: EvidenceSource = EvidenceSource.UNKNOWN,
) -> NormalizedError:
    """Build a normalized error with only generic, safe content."""

    return NormalizedError(
        code=code,
        retryability=retryability_for(code),
        message=_SAFE_MESSAGES[code],
        status_code=status_code,
        provider_request_id=provider_request_id,
        evidence_source=evidence_source,
    )


def sanitize_exception_code(error: BaseException) -> FailureCode:
    """Map domain exception classes to failure codes without reading messages."""

    from cortexroute.domain import (
        DestinationPolicyError,
        InvalidRequestError,
        PolicyRejectionError,
        UnknownModelError,
        UnsupportedProviderError,
    )

    if isinstance(error, InvalidRequestError):
        return FailureCode.INVALID_REQUEST
    if isinstance(error, DestinationPolicyError):
        return FailureCode.POLICY_REJECTION
    if isinstance(error, PolicyRejectionError):
        return FailureCode.POLICY_REJECTION
    if isinstance(error, UnsupportedProviderError):
        return FailureCode.UNSUPPORTED_PROVIDER
    if isinstance(error, UnknownModelError):
        return FailureCode.UNKNOWN_MODEL
    if isinstance(error, DomainError):
        return FailureCode.INTERNAL_ADAPTER_ERROR
    return FailureCode.UNKNOWN_PROVIDER_ERROR
