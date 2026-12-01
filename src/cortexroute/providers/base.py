"""Provider-neutral adapter protocol.

The protocol contains no provider SDK types and exposes no raw provider objects.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from cortexroute.domain import (
    EvidenceSource,
    ExecutionRequest,
    ModelCapabilities,
    ModelSpec,
    NormalizedResponse,
)


class AdapterHealth(BaseModel):
    """Configuration-level adapter state; never provider readiness."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    configured: bool
    invocation_allowed: bool
    evidence_source: EvidenceSource


@runtime_checkable
class ProviderAdapter(Protocol):
    """Async text-generation adapter contract."""

    @property
    def provider_name(self) -> str:
        """Stable provider identifier."""

    async def execute(self, request: ExecutionRequest, model: ModelSpec) -> NormalizedResponse:
        """Execute one bounded request and return a normalized response."""

    def health(self) -> AdapterHealth:
        """Return configuration-level health without network access."""

    def capabilities(self) -> ModelCapabilities:
        """Return declared capabilities from registry metadata."""

    async def aclose(self) -> None:
        """Close owned resources; caller-owned clients remain open."""
