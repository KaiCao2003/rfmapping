"""Saved sector centers retain their neuronal identity when loaded as rows."""
import RF.profiles as rf_profiles_module

import json

import numpy as np
import pandas as pd

from RF.rflocate import RFResult, save_rf


def test_load_rf_centers_keeps_all_sectors_and_saved_unit_order(monkeypatch):
    centers = np.array([
        [[0, 1, 0], [0, 0, 1]],
        [[0, 0, 0], [0, 0, 0]],
        [[1, 0, 0], [0, 0, 0]],
    ], dtype=np.uint8)
    result = RFResult(centers, centers, [23, 99, 7], {}, "saved-centers")
    monkeypatch.setattr(rf_profiles_module, "load_detected_rf", lambda path: result)
    monkeypatch.setattr(rf_profiles_module, "load_rf_grid", lambda path: (
        np.array([-60., 0., 60.]), np.array([-20., 20.]),
    ))
    loaded = rf_profiles_module.load_rf_centers("recording.rfmap", probe="B")
    expected = pd.DataFrame(
        {"rf_x_deg": [0., 60., -60.], "rf_y_deg": [-20., 20., -20.]},
        index=pd.MultiIndex.from_tuples(
            [("B", 23), ("B", 23), ("B", 7)], names=["probe", "unit_id"],
        ),
    )
    pd.testing.assert_frame_equal(loaded, expected)


def test_load_rf_centers_selects_corrected_sidecar_and_keeps_same_x_centers(tmp_path):
    source = tmp_path / "recording.rfmap"
    corrected_path = tmp_path / "corrected.npz"
    centers = np.array([[[0, 1, 0], [0, 0, 0], [0, 1, 0]]], dtype=np.uint8)
    old_centers = centers.copy()
    old_centers[0, 2, 1] = 0
    save_rf(RFResult(centers, old_centers, [23], {}, "old-centers"), source.with_suffix(".npz"))
    save_rf(RFResult(centers, centers, [23], {}, "corrected-centers"), corrected_path)
    source.write_text(json.dumps({"xPositions": [-60, 0, 60], "yPositions": [-20, 0, 20]}))

    loaded = rf_profiles_module.load_rf_centers(source, probe="B", detected_rf_path=corrected_path)
    expected = pd.DataFrame(
        {"rf_x_deg": [0., 0.], "rf_y_deg": [-20., 20.]},
        index=pd.MultiIndex.from_tuples(
            [("B", 23), ("B", 23)], names=["probe", "unit_id"],
        ),
    )
    pd.testing.assert_frame_equal(loaded, expected)
    pd.testing.assert_frame_equal(rf_profiles_module.load_rf_centers(source, probe="B"), expected.iloc[:1])


def test_indexed_grid_leaves_unit_payloads_unopened(tmp_path, monkeypatch, write_indexed_rfmap):
    source = write_indexed_rfmap(tmp_path / "grid.rfmap", {
        "unitPool": [17], "xPositions": [-60., 0., 60.], "yPositions": [0.],
        "timeBinEdges": [0., .2], "occupancyTimeSec": [[1., 1., 1.]],
        "unitsSpikeCounts": [[[[0.], [1.], [0.]]]],
    })
    opened = []
    with np.load(source) as archive:
        archive_type = type(archive)
    original = archive_type.__getitem__

    def record_entry(archive, key):
        opened.append(key)
        return original(archive, key)

    monkeypatch.setattr(archive_type, "__getitem__", record_entry)
    x, y = rf_profiles_module.load_rf_grid(source)
    np.testing.assert_array_equal(x, [-60., 0., 60.])
    np.testing.assert_array_equal(y, [0.])
    assert opened == ["xPositions", "yPositions"]
