"""Unit tests for the shared provider failure taxonomy."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cortexroute.domain import (
    DestinationPolicyError,
    DomainIssue,
    EvidenceSource,
    FailureCode,
    InvalidRequestError,
    NormalizedError,
    Retryability,
    UnknownModelError,
)
from cortexroute.providers import build_error, retryability_for, sanitize_exception_code


def test_every_failure_code_has_a_generic_message() -> None:
    secret = "synthetic-secret-42"

    for code in FailureCode:
        error = build_error(
            code,
            status_code=503,
            provider_request_id=None,
            evidence_source=EvidenceSource.UNKNOWN,
        )
        assert error.code is code
        assert error.message
        assert secret not in error.message
        assert "/" not in error.message
        assert "?" not in error.message


def test_retryability_is_explicit() -> None:
    assert retryability_for(FailureCode.RATE_LIMITING) is Retryability.RETRYABLE
    assert retryability_for(FailureCode.INVALID_CREDENTIAL) is Retryability.NOT_RETRYABLE
    assert retryability_for(FailureCode.UNKNOWN_PROVIDER_ERROR) is Retryability.UNKNOWN


def test_sanitize_exception_maps_domain_errors_without_messages() -> None:
    secret = "synthetic-secret-42"

    assert (
        sanitize_exception_code(InvalidRequestError((DomainIssue(field="prompt", code=secret),)))
        is FailureCode.INVALID_REQUEST
    )
    assert sanitize_exception_code(UnknownModelError.single("model_key", "unknown")) is (
        FailureCode.UNKNOWN_MODEL
    )
    assert (
        sanitize_exception_code(DestinationPolicyError.single("base_url", "non_loopback"))
        is FailureCode.POLICY_REJECTION
    )
    assert sanitize_exception_code(RuntimeError(secret)) is FailureCode.UNKNOWN_PROVIDER_ERROR


def test_normalized_error_rejects_raw_provider_content() -> None:
    with pytest.raises(ValidationError):
        NormalizedError(
            code=FailureCode.INVALID_RESPONSE,
            retryability=Retryability.NOT_RETRYABLE,
            message="Bearer sk-secret error with raw payload",
        )


def test_status_code_is_optional_but_bounded() -> None:
    error = build_error(FailureCode.TIMEOUT, status_code=None)

    assert error.status_code is None
    with pytest.raises(ValidationError):
        NormalizedError(
            code=FailureCode.TIMEOUT,
            retryability=Retryability.RETRYABLE,
            message="Provider request timed out.",
            status_code=99,
        )
