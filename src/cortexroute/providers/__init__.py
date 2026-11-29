"""Provider adapters and shared transport contracts."""

from cortexroute.providers.base import AdapterHealth, ProviderAdapter
from cortexroute.providers.errors import (
    ProviderInvocationError,
    build_error,
    retryability_for,
    sanitize_exception_code,
)
from cortexroute.providers.simulation import SimulationFailure, SimulationProvider

__all__ = [
    "AdapterHealth",
    "ProviderAdapter",
    "ProviderInvocationError",
    "SimulationFailure",
    "SimulationProvider",
    "build_error",
    "retryability_for",
    "sanitize_exception_code",
]
