"""Sanitized domain-level errors.

These errors carry field names and stable codes only. Submitted values, provider
payloads, credentials, prompts, and raw exception text are never included.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DomainIssue:
    """A value-free validation issue."""

    field: str
    code: str


class DomainError(ValueError):
    """Base error with a sanitized, value-free message."""

    def __init__(self, issues: tuple[DomainIssue, ...]) -> None:
        self.issues = issues
        parts = [f"{issue.field} ({issue.code})" for issue in issues]
        detail = "; ".join(parts) if parts else "unknown issue"
        super().__init__(f"Domain validation failed: {detail}")

    @classmethod
    def single(cls, field: str, code: str) -> DomainError:
        return cls((DomainIssue(field=field, code=code),))


class InvalidRequestError(DomainError):
    """The execution request violates the provider-neutral contract."""


class UnsupportedProviderError(DomainError):
    """The provider is not registered or not permitted."""


class UnknownModelError(DomainError):
    """The model key is absent from the active registry."""


class PolicyRejectionError(DomainError):
    """A safety, destination, credential, or execution policy rejected the call."""


class DestinationPolicyError(PolicyRejectionError):
    """The HTTP destination violates its provider policy."""


class RegistryError(DomainError):
    """The registry or provider metadata snapshot is invalid."""


class AdapterError(DomainError):
    """An adapter could not produce a normalized result."""
