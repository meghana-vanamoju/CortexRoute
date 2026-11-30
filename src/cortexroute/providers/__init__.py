"""Provider adapters and shared transport contracts."""

from cortexroute.providers.base import AdapterHealth, ProviderAdapter
from cortexroute.providers.errors import (
    ProviderInvocationError,
    build_error,
    retryability_for,
    sanitize_exception_code,
)
from cortexroute.providers.factory import ProviderAdapterFactory
from cortexroute.providers.gemini import GeminiProvider
from cortexroute.providers.groq import GroqProvider
from cortexroute.providers.http_utils import (
    ManagedHttpClient,
    create_managed_client,
    error_from_response,
    failure_code_for_status,
    validate_provider_url,
)
from cortexroute.providers.ollama import OllamaProvider
from cortexroute.providers.openrouter import OpenRouterProvider
from cortexroute.providers.simulation import SimulationFailure, SimulationProvider

__all__ = [
    "AdapterHealth",
    "GeminiProvider",
    "GroqProvider",
    "ManagedHttpClient",
    "OllamaProvider",
    "OpenRouterProvider",
    "ProviderAdapter",
    "ProviderAdapterFactory",
    "ProviderInvocationError",
    "SimulationFailure",
    "SimulationProvider",
    "build_error",
    "create_managed_client",
    "error_from_response",
    "failure_code_for_status",
    "retryability_for",
    "sanitize_exception_code",
    "validate_provider_url",
]
