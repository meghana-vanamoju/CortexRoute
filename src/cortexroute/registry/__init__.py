"""Versioned model registry loading for CortexRoute."""

from cortexroute.registry.loader import (
    DEFAULT_MODEL_REGISTRY_RESOURCE,
    DEFAULT_PROVIDER_METADATA_RESOURCE,
    ModelRegistry,
    load_model_registry,
)

__all__ = [
    "DEFAULT_MODEL_REGISTRY_RESOURCE",
    "DEFAULT_PROVIDER_METADATA_RESOURCE",
    "ModelRegistry",
    "load_model_registry",
]
