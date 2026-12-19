"""Runtime adapter factory.

Simulation is the default. Live mode is explicit opt-in and limited to approved
local Ollama providers (no paid cloud API calls).
"""

from __future__ import annotations

from collections.abc import Callable

from cortexroute.config.settings import Settings
from cortexroute.domain import (
    EvidenceSource,
    ModelSpec,
    PolicyRejectionError,
    ProviderName,
    UnsupportedProviderError,
)
from cortexroute.providers.base import ProviderAdapter
from cortexroute.providers.gemini import GeminiProvider
from cortexroute.providers.groq import GroqProvider
from cortexroute.providers.ollama import OllamaProvider
from cortexroute.providers.openrouter import OpenRouterProvider
from cortexroute.providers.simulation import SimulationProvider
from cortexroute.registry import ModelRegistry

AdapterBuilder = Callable[[ModelSpec, Settings], ProviderAdapter]
_DEFAULT_MODEL_KEYS: dict[ProviderName, str] = {
    ProviderName.SIMULATION: "simulation/mock-echo-v1",
}
# Cloud providers remain fail-closed in product runtime until separately approved
# defensible policy exists (owner instruction / AGENTS.md).
LIVE_ALLOWED_PROVIDERS: frozenset[ProviderName] = frozenset({ProviderName.OLLAMA})


class ProviderAdapterFactory:
    """Construct adapters for simulation or explicitly approved live execution."""

    def __init__(self, registry: ModelRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings
        self._builders: dict[ProviderName, AdapterBuilder] = {
            ProviderName.SIMULATION: lambda model, config: SimulationProvider(
                model=model, seed=config.random_seed
            ),
            ProviderName.OLLAMA: lambda model, config: OllamaProvider(
                model=model,
                base_url=str(config.ollama_base_url) if config.ollama_base_url else None,
                timeout_seconds=config.ollama_timeout_seconds or config.request_timeout_seconds,
                evidence_source=EvidenceSource.LIVE_API,
            ),
            ProviderName.GROQ: lambda model, config: GroqProvider(
                model=model,
                api_key=config.groq_api_key,
                base_url=str(config.groq_base_url) if config.groq_base_url else None,
                timeout_seconds=config.request_timeout_seconds,
                evidence_source=EvidenceSource.LIVE_API,
            ),
            ProviderName.GEMINI: lambda model, config: GeminiProvider(
                model=model,
                api_key=config.gemini_api_key,
                base_url=str(config.gemini_base_url) if config.gemini_base_url else None,
                timeout_seconds=config.request_timeout_seconds,
                evidence_source=EvidenceSource.LIVE_API,
            ),
            ProviderName.OPENROUTER: lambda model, config: OpenRouterProvider(
                model=model,
                api_key=config.openrouter_api_key,
                base_url=str(config.openrouter_base_url) if config.openrouter_base_url else None,
                timeout_seconds=config.request_timeout_seconds,
                evidence_source=EvidenceSource.LIVE_API,
            ),
        }

    def register(self, provider: ProviderName, builder: AdapterBuilder) -> None:
        """Register an adapter builder; activation policy is enforced separately."""

        if not isinstance(provider, ProviderName):
            raise UnsupportedProviderError.single("provider", "not_registered")
        self._builders[provider] = builder

    def create(self, provider: ProviderName | str, model_key: str | None = None) -> ProviderAdapter:
        """Create an adapter for the configured execution mode."""

        normalized = self._normalize(provider)
        mode = self._settings.execution_mode
        if mode == "simulation":
            if normalized is not ProviderName.SIMULATION:
                raise PolicyRejectionError.single("provider", "live_adapter_disabled_in_simulation")
            key = model_key or _DEFAULT_MODEL_KEYS[normalized]
        elif mode == "live":
            if normalized not in LIVE_ALLOWED_PROVIDERS:
                raise PolicyRejectionError.single("provider", "live_provider_not_approved")
            if model_key is None:
                raise PolicyRejectionError.single("model_key", "required_for_live_execution")
            key = model_key
        else:
            raise PolicyRejectionError.single("execution_mode", "unsupported")

        builder = self._builders.get(normalized)
        if builder is None:
            raise UnsupportedProviderError.single("provider", "not_registered")

        model = self._registry.get_model(key)
        if model.provider is not normalized:
            raise PolicyRejectionError.single("model_key", "provider_mismatch")
        return builder(model, self._settings)

    def create_for_model(self, model_key: str) -> ProviderAdapter:
        """Create the runtime adapter for one explicitly registered model key."""

        model = self._registry.get_model(model_key)
        return self.create(model.provider, model_key)

    def registered_providers(self) -> tuple[ProviderName, ...]:
        """Return builder registrations; this is not an activation guarantee."""

        return tuple(self._builders)

    @staticmethod
    def _normalize(provider: ProviderName | str) -> ProviderName:
        if isinstance(provider, ProviderName):
            return provider
        if not isinstance(provider, str):
            raise UnsupportedProviderError.single("provider", "not_registered")
        try:
            return ProviderName(provider)
        except ValueError:
            raise UnsupportedProviderError.single("provider", "not_registered") from None
