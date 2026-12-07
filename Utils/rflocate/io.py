"""Native RF storage with the historical rate-conversion and CSV interfaces."""

import csv
from pathlib import Path

import numpy as np

from RF.rflocate.io import _decode_rf_maps, _read_rf_source, load_rf, load_rf_tc, save_rf
from RF.rflocate._validation import _axis_name, _bool_value
from ._cache import rf_result_path
from .models import RFMapList

__all__ = ["load_rfmap", "load_rf", "save_rf", "rf_result_path", "save_rf_tc", "load_rf_tc"]


def load_rf_maps(path: str | Path, *, unit_firing_rate: bool = False) -> RFMapList:
    source = Path(path)
    convert = _bool_value(unit_firing_rate, "unit_firing_rate")
    maps = _decode_rf_maps(_read_rf_source(source), source, RFMapList)
    return maps.to_firing_rate() if convert else maps


load_rfmap = load_rf_maps


def save_rf_tc(maps: RFMapList, path: str | Path, *, axis: str = "x") -> None:
    """Write prepared RF profiles as unit IDs and native coordinate columns.

    Maps must already have one time bin and one collapsed spatial axis.
    Values, missing bins, unit order, and retained coordinates are written as
    supplied; this function performs no aggregation, selection, or detection.
    """
    axis = _axis_name(axis)
    values = maps.to_1d_array(axis=axis)
    coordinates = getattr(maps[0], f"{axis}_positions")
    if any(not np.array_equal(getattr(item, f"{axis}_positions"), coordinates) for item in maps):
        raise ValueError("RF tuning curves must share one coordinate axis")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["unit_id", *coordinates])
        writer.writerows([unit_id, *row] for unit_id, row in zip(maps.unit_ids, values, strict=True))
