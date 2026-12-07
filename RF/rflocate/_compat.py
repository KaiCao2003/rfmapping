"""Array views retained for notebooks using RFMap.rf_1d and RFMap.rf_2d."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import detection
from ._validation import _axis_name, _bool_value, _readonly_array
from .results import _rf_result_for_map


class _RFDetectionCompatibility:
    __slots__ = ()
    _detection = detection

    @property
    def _rf_input_maps(self):
        return self._maps if self._rf_is_batch else (self,)

    def _detect_rf(self, trials, **options):
        return self._detection._detect_trials(
            trials, maps=self._rf_input_maps, is_batch=self._rf_is_batch, **options,
        )

    def rf_2d(
            self,
            trials: Mapping[str, Any] | None = None,
            *,
            rf_type: str = "excitatory",
            is_shuffle: bool = False,
            drop_bins: int = 2,
            is_center: bool = False,
            result_path: str | Path | None = None,
            show_progress: bool = True,
            **options: Any,
    ) -> NDArray[np.uint8]:
        """Return the final 2-D RF mask or its discrete weighted center.

        ``rf_type="inhibitory"`` selects spatially decreased responses instead
        of the default increased responses. An explicit ``alternative``
        overrides ``rf_type`` for compatibility with existing calls.
        ``is_center=False`` returns the complete mask; ``True`` returns one
        response-weighted bin per region, using the center convention recorded in
        the manifest. A ``.npz`` ``result_path`` persists both views, so switching ``is_center`` later
        does not repeat detection.  ``drop_bins`` is used only by exploratory
        ``is_shuffle=False`` runs and removes connected components whose size
        is less than or equal to the cutoff.
        ``exclude_zero_bins=True`` additionally omits missing and zero responses
        from each unit's spatial mean, SD, and candidate mask. Batch results
        retain a leading unit axis; single-unit results have shape ``(y, x)``.
        """

        center_only = _bool_value(is_center, "is_center")
        progress = _bool_value(show_progress, "show_progress")
        mask, center = self._detection._rf_output_arrays(
            cache=self._rf_result_cache,
            maps=self._rf_input_maps,
            is_batch=self._rf_is_batch,
            trials=trials,
            detect=self._detect_rf,
            rf_type=rf_type,
            is_shuffle=is_shuffle,
            drop_bins=drop_bins,
            result_path=result_path,
            show_progress=progress,
            center_progress=progress and center_only,
            options=options,
        )
        return center if center_only else mask

    def rf_1d(
            self,
            trials: Mapping[str, Any] | None = None,
            axis: str = "x",
            *,
            collapse_from_2d: bool = False,
            detected_rf: Mapping[str, Any] | None = None,
            rf_type: str = "excitatory",
            is_shuffle: bool = False,
            drop_bins: int = 2,
            is_center: bool = False,
            result_path: str | Path | None = None,
            show_progress: bool = True,
            **options: Any,
    ) -> NDArray[np.uint8]:
        """Detect RF after summing responses onto x or y (default: mean + 1 SD).

        ``collapse_from_2d=True`` purely projects the supplied ``detected_rf``
        result, loaded with ``read_rf_result``. It never starts detection or
        saves a result. Use ``sum_to_1d`` to aggregate response values instead.
        ``rf_type="inhibitory"`` selects decreased responses (mean - 0.75 SD).
        An explicit ``alternative`` overrides ``rf_type``.
        ``exclude_zero_bins=True`` filters missing and zero responses after
        summing onto the requested axis. Batch results retain a leading unit axis.
        """

        normalized_axis = _axis_name(axis)
        if _bool_value(collapse_from_2d, "collapse_from_2d"):
            if detected_rf is None:
                raise ValueError("collapse_from_2d=True requires a loaded detected_rf result")
            if trials is not None or is_shuffle or result_path is not None or options:
                raise ValueError("projecting detected_rf does not accept detection or saving options")
            center_only = _bool_value(is_center, "is_center")
            matrices = [
                _rf_result_for_map(detected_rf, item, center_only=center_only)
                for item in self._rf_input_maps
            ]
            matrix = np.stack(matrices) if self._rf_is_batch else matrices[0]
        else:
            if detected_rf is not None:
                raise ValueError("detected_rf requires collapse_from_2d=True")
            center_only = _bool_value(is_center, "is_center")
            progress = _bool_value(show_progress, "show_progress")
            options.setdefault("cluster_forming_z", 0.75 if rf_type == "inhibitory" else 1.0)
            mask, center = self._detection._rf_output_arrays(
                cache=self._rf_result_cache,
                maps=self._rf_input_maps,
                is_batch=self._rf_is_batch,
                trials=trials,
                detect=self._detect_rf,
                rf_type=rf_type,
                is_shuffle=is_shuffle,
                drop_bins=drop_bins,
                result_path=result_path,
                show_progress=progress,
                center_progress=progress and center_only,
                options=options,
                collapse_axis=normalized_axis,
            )
            matrix = center if center_only else mask
        collapsed_axis = (0 if normalized_axis == "x" else 1) + int(self._rf_is_batch)
        return _readonly_array(
            np.any(matrix != 0, axis=collapsed_axis),
            dtype=np.uint8,
        )
