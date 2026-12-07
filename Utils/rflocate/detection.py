"""Explicit RF detection, with legacy array views delegated here."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray
from RF.rflocate.detection import (
    _compute_rf_output, _detect_trials, _rf_detection_inputs, _rf_detection_parameters,
    _rf_result_key_arrays,
)
from RF.rflocate._detector import _RF_DETECTION_OPTION_DEFAULTS as _CURRENT_OPTIONS, _label_clusters
from ._validation import (
    _axis_name,
    _bool_value,
    _nonnegative_integer,
)
from .results import RFResult
if TYPE_CHECKING:
    from .models import RFMap

__all__ = ["detect_rf"]

# These are the options included in historical cache keys.
_RF_DETECTION_OPTION_DEFAULTS = {
    name: default for name, default in _CURRENT_OPTIONS.items()
    if name not in {"reference", "surround_decay"}
}


def _rf_result_manifest(
        maps: Sequence["RFMap"],
        parameters: Mapping[str, Any],
) -> dict[str, Any]:
    from ._cache import _rf_source_path

    first = maps[0]
    if any(_rf_source_path(item.source_path) != _rf_source_path(first.source_path) for item in maps):
        raise ValueError("RF detection maps must share one source")
    return {
        "schema_name": "rfmapping-rf-result",
        "detector_algorithm": (
            "cluster-permutation-v1"
            if parameters["is_shuffle"]
            else "pooled-spatial-z-v3-zero-filled"
        ),
        "center_algorithm": "component-response-weighted-medoid-v2",
        "nonshuffle_filter": "drop-small-components-inclusive-v1",
        "grid_shape": [first.n_y, first.n_x],
        "storage_shape": [len(maps), first.n_y, first.n_x],
        "x_positions": first.x_positions.tolist(),
        "y_positions": first.y_positions.tolist(),
        "source_path": _rf_source_path(first.source_path),
        "time_range_s": list(first.time_window_s),
        "response_units": first.metadata.get("responseUnits", "spike_count"),
        "response_normalization": first.metadata.get("responseNormalization", "none"),
        "parameters": dict(parameters),
    }


def _rf_output_arrays(
        *,
        cache: dict[str, Any],
        maps: Sequence["RFMap"],
        is_batch: bool,
        trials: Mapping[str, Any] | None,
        detect: Any,
        rf_type: str,
        is_shuffle: bool,
        drop_bins: int,
        result_path: str | Path | None,
        show_progress: bool,
        center_progress: bool,
        options: Mapping[str, Any],
        collapse_axis: str | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Return one reusable mask-center result for the public RF views."""

    run_shuffle = _bool_value(is_shuffle, "is_shuffle")
    parsed_drop_bins = _nonnegative_integer(drop_bins, "drop_bins")
    options = dict(options)
    if rf_type not in ("excitatory", "inhibitory"):
        raise ValueError("rf_type must be 'excitatory' or 'inhibitory'")
    # Preserve explicit alternative= calls from the original public API.
    if rf_type == "inhibitory":
        options.setdefault("alternative", "less")
    exclude_zero_bins = _bool_value(
        options.pop("exclude_zero_bins", False), "exclude_zero_bins",
    )
    if run_shuffle and exclude_zero_bins:
        raise ValueError("exclude_zero_bins is only supported when is_shuffle=False")
    parameters = _rf_detection_parameters(
        is_shuffle=run_shuffle,
        drop_bins=parsed_drop_bins,
        options=options, defaults=_RF_DETECTION_OPTION_DEFAULTS,
    )
    parameters["exclude_zero_bins"] = exclude_zero_bins

    target: Path | None = None
    if result_path is not None:
        target = Path(result_path)
        if target.suffix.lower() != ".npz":
            raise ValueError("result_path must end with '.npz'")

    aligned = _rf_detection_inputs(
        maps, trials, run_shuffle=run_shuffle,
        exclude_zero_bins=exclude_zero_bins, collapse_axis=collapse_axis,
    )

    # Hash the inputs even for the in-memory fast path. In no-shuffle mode the
    # key comes only from the pooled map; a supplied trial mapping is ignored.
    manifest = _rf_result_manifest(maps, parameters)
    if collapse_axis is not None:
        manifest["collapse_axis"] = collapse_axis
        manifest["grid_shape"] = list(aligned["shape"])
        manifest["storage_shape"] = [len(maps), *aligned["shape"]]
        manifest["x_positions"] = aligned["x_positions"].tolist()
        manifest["y_positions"] = aligned["y_positions"].tolist()
    from ._cache import build_rf_result_cache_key, load_rf_result

    result_key = build_rf_result_cache_key(
        arrays=_rf_result_key_arrays(aligned),
        manifest=manifest,
    )
    memory_hit = (
            cache.get("result_key") == result_key
            and "mask_2d" in cache
            and "center_2d" in cache
    )
    mask: NDArray[np.uint8] | None = (
        cache["mask_2d"] if memory_hit else None
    )
    center: NDArray[np.uint8] | None = (
        cache["center_2d"] if memory_hit else None
    )

    if memory_hit and target is None:
        assert mask is not None and center is not None
        return mask, center

    disk_hit = False
    if target is not None:
        stored = load_rf_result(target, expected_cache_key=result_key)
        if stored is not None:
            expected_unit_ids = np.asarray(
                [rf_map.unit_id for rf_map in maps],
                dtype=np.int64,
            )
            if not np.array_equal(stored["unit_ids"], expected_unit_ids):
                raise RuntimeError(
                    "RF result unit IDs do not match the requested maps"
                )
            expected_shape = tuple(manifest["storage_shape"])
            stored_mask = stored["mask_2d"]
            stored_center = stored["center_2d"]
            if stored_mask.shape != expected_shape:
                raise RuntimeError(
                    "RF result shape does not match the requested maps"
                )
            mask = stored_mask if is_batch else stored_mask[0]
            center = stored_center if is_batch else stored_center[0]
            disk_hit = True

    if mask is None or center is None:
        mask, center = _compute_rf_output(
            aligned, is_batch=is_batch, detect=detect, run_shuffle=run_shuffle,
            label_regions=_label_clusters,
            exclude_zero_bins=exclude_zero_bins, collapse_axis=collapse_axis,
            drop_bins=parsed_drop_bins, parameters=parameters, options=options,
            show_progress=show_progress, center_progress=center_progress,
        )

    cache.clear()
    cache.update(
        {
            "result_key": result_key,
            "parameters": parameters,
            "manifest": manifest,
            "mask_2d": mask,
            "center_2d": center,
        }
    )

    if target is not None and not disk_hit:
        from ._cache import save_rf_result

        save_rf_result(
            target,
            mask_2d=mask if is_batch else mask[np.newaxis, ...],
            center_2d=center if is_batch else center[np.newaxis, ...],
            unit_ids=[rf_map.unit_id for rf_map in maps],
            manifest=manifest,
            cache_key=result_key,
        )
    return mask, center


def detect_rf(
    maps, trials: Mapping[str, Any] | None = None, *,
    dimension: str = "2d", axis: str = "x", rf_type: str = "excitatory",
    is_shuffle: bool = False, drop_bins: int = 2,
    result_path: str | Path | None = None, show_progress: bool = False,
    **options: Any,
) -> RFResult:
    """Explicitly detect RFs in a prepared RFMap or RFMapList.

    The response window must already be reduced to one time bin. ``dimension``
    selects a 2-D detection or a direct 1-D detection after spatial summation.
    To project an existing result, use ``RFResult.project`` instead. Results
    always retain ``(unit, y, x)`` axes, including single-unit inputs. Supplying
    ``result_path`` explicitly enables disk caching/saving; otherwise this call
    performs no file I/O and stores no detection state on the input maps.
    """
    from functools import partial
    from .models import RFMap, RFMapList

    if not isinstance(maps, (RFMap, RFMapList)):
        raise TypeError("maps must be an RFMap or RFMapList")
    if dimension not in ("2d", "1d"):
        raise ValueError("dimension must be '2d' or '1d'")
    input_maps = (maps,) if isinstance(maps, RFMap) else tuple(maps)
    collapse_axis = _axis_name(axis) if dimension == "1d" else None
    if dimension == "1d":
        options.setdefault("cluster_forming_z", 0.75 if rf_type == "inhibitory" else 1.0)
    progress = _bool_value(show_progress, "show_progress")
    cache = {}
    mask, center = _rf_output_arrays(
        cache=cache, maps=input_maps, is_batch=True, trials=trials,
        detect=partial(_detect_trials, maps=input_maps, is_batch=True),
        rf_type=rf_type, is_shuffle=is_shuffle, drop_bins=drop_bins,
        result_path=result_path, show_progress=progress, center_progress=progress,
        options=options, collapse_axis=collapse_axis,
    )
    return RFResult(
        mask_2d=mask, center_2d=center,
        unit_ids=[item.unit_id for item in input_maps],
        manifest=cache["manifest"], cache_key=cache["result_key"],
    )
