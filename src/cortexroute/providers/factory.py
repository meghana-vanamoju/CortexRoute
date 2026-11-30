"""Runtime adapter factory with simulation-only activation in Stage 3A."""

from __future__ import annotations

from collections.abc import Callable

from cortexroute.config.settings import Settings
from cortexroute.domain import (
    ModelSpec,
    PolicyRejectionError,
    ProviderName,
    UnsupportedProviderError,
)
from cortexroute.providers.base import ProviderAdapter
from cortexroute.providers.simulation import SimulationProvider
from cortexroute.registry import ModelRegistry

AdapterBuilder = Callable[[ModelSpec, Settings], ProviderAdapter]
_DEFAULT_MODEL_KEYS: dict[ProviderName, str] = {
    ProviderName.SIMULATION: "simulation/mock-echo-v1",
}


class ProviderAdapterFactory:
    """Construct approved adapters without coupling execution to vendors."""

    def __init__(self, registry: ModelRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings
        self._builders: dict[ProviderName, AdapterBuilder] = {
            ProviderName.SIMULATION: lambda model, config: SimulationProvider(
                model=model, seed=config.random_seed
            ),
        }

    def register(self, provider: ProviderName, builder: AdapterBuilder) -> None:
        """Register an adapter builder; activation policy is enforced separately."""

        if not isinstance(provider, ProviderName):
            raise UnsupportedProviderError.single("provider", "not_registered")
        self._builders[provider] = builder

    def create(self, provider: ProviderName | str, model_key: str | None = None) -> ProviderAdapter:
        """Create a simulation adapter; real adapters are blocked in Stage 3A."""

        normalized = self._normalize(provider)
        if self._settings.execution_mode != "simulation":
            raise PolicyRejectionError.single("execution_mode", "unsupported")
        if normalized is not ProviderName.SIMULATION:
            raise PolicyRejectionError.single("provider", "live_adapter_disabled")
        builder = self._builders.get(normalized)
        if builder is None:
            raise UnsupportedProviderError.single("provider", "not_registered")

        key = model_key or _DEFAULT_MODEL_KEYS[normalized]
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
