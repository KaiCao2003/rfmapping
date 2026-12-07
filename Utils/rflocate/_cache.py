"""Shared RF persistence with the historical sidecar naming convention."""

import os
from pathlib import Path

from RF.rflocate._cache import (
    RF_RESULT_CACHE_SCHEMA_VERSION, RFResult, RFResultCache, RFResultCacheError,
    build_rf_result_cache_key, load_rf_result, read_rf_result, save_rf_result,
)
from .results import _rf_source_path

__all__ = ["RFResult", "RFResultCacheError", "read_rf_result", "rf_result_path"]


def rf_result_path(
    source_path: str | os.PathLike[str],
    *,
    dimension: str = "2d",
    rf_type: str = "excitatory",
) -> Path:
    """Return a saved detection path, preserving dimension and polarity."""

    source = Path(source_path)
    if source.suffix.lower() == ".npz":
        raise ValueError("source_path must not already end with '.npz'")
    if dimension not in ("2d", "1d"):
        raise ValueError("dimension must be '2d' or '1d'")
    if rf_type not in ("excitatory", "inhibitory"):
        raise ValueError("rf_type must be 'excitatory' or 'inhibitory'")
    stem = source.stem if source.suffix else source.name
    if rf_type == "inhibitory":
        stem += "_inhibitory"
    if dimension == "1d":
        stem += "_1d"
    return source.with_name(stem + ".npz")
