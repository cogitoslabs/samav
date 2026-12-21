"""Strictly window-local EEG and peripheral feature extractors with lazy heavy imports."""

from typing import TYPE_CHECKING

from samav.features.schemas import FeatureCacheMetadata

if TYPE_CHECKING:
    from samav.features.cache import (
        FeatureCacheBundle,
        compute_feature_config_hash,
        extract_or_load_classical_features,
    )

_CACHE_EXPORTS = frozenset(
    {
        "FeatureCacheBundle",
        "compute_feature_config_hash",
        "extract_or_load_classical_features",
    }
)


def __getattr__(name: str) -> object:
    if name in _CACHE_EXPORTS:
        from samav.features import cache

        return getattr(cache, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "FeatureCacheBundle",
    "FeatureCacheMetadata",
    "compute_feature_config_hash",
    "extract_or_load_classical_features",
]
