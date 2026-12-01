"""Versioned model registry loading for CortexRoute."""

from cortexroute.registry.loader import (
    DEFAULT_MODEL_REGISTRY_RESOURCE,
    DEFAULT_PROVIDER_METADATA_RESOURCE,
    ModelRegistry,
    load_model_registry,
)
from cortexroute.registry.pricing import (
    DEFAULT_PRICING_SNAPSHOT_RESOURCE,
    PricingEntry,
    PricingSnapshot,
    load_pricing_snapshot,
)

__all__ = [
    "DEFAULT_MODEL_REGISTRY_RESOURCE",
    "DEFAULT_PRICING_SNAPSHOT_RESOURCE",
    "DEFAULT_PROVIDER_METADATA_RESOURCE",
    "ModelRegistry",
    "PricingEntry",
    "PricingSnapshot",
    "load_model_registry",
    "load_pricing_snapshot",
]
