"""Custom model loading for PolyPythias and decoupled-seed Pythia variants."""

from .custom_loader import (
    VARIANT_MAP,
    is_custom_variant,
    load_by_name,
    load_pythia_variant,
)

__all__ = [
    "VARIANT_MAP",
    "is_custom_variant",
    "load_by_name",
    "load_pythia_variant",
]
