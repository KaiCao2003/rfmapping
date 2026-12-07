"""Generate an ADC-clock grey reference for the existing RF detector."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import loadmat


def grey_window_edges(onsets_s, grey_duration_s, recording_start_s):
    """Divide the logged initial grey into windows at the measured stimulus period."""
    onsets = np.asarray(onsets_s, dtype=float).ravel()
    periods = np.diff(onsets)
    if not periods.size or not np.all(np.isfinite(onsets)) or np.any(periods <= 0):
        raise ValueError("grey reference requires increasing measured stimulus onsets")
    if not np.isfinite(grey_duration_s) or grey_duration_s <= 0:
        raise ValueError("grey reference requires a positive initialization duration")
    n_windows = round(grey_duration_s / float(np.median(periods)))
    start = onsets[0] - grey_duration_s
    if n_windows < 2 or not np.isfinite(recording_start_s) or start < recording_start_s:
        raise ValueError("the recording must cover the initial grey and at least two windows")
    return np.linspace(start, onsets[0], n_windows + 1)


def grey_rate_table(times_s, clusters, edges_s):
    """Return [unit ID, mean Hz, sample SD Hz] including units silent during grey."""
    times = np.asarray(times_s).reshape(-1)
    clusters = np.asarray(clusters).reshape(-1)
    if times.shape != clusters.shape:
        raise ValueError("spike times and cluster IDs must be aligned")
    ids = np.unique(clusters)
    start, stop = np.searchsorted(times, edges_s[[0, -1]])
    rows = np.searchsorted(ids, clusters[start:stop])
    bins = np.searchsorted(edges_s, times[start:stop], side="right") - 1
    n = len(edges_s) - 1
    counts = np.bincount(rows * n + bins, minlength=len(ids) * n).reshape(len(ids), n)
    # Equal exposures let us convert both statistics to Hz after taking the SD of integer counts.
    width_s = (edges_s[-1] - edges_s[0]) / n
    return np.column_stack((ids, counts.mean(axis=1) / width_s, counts.std(axis=1, ddof=1) / width_s))


def _save_array(path, array):
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        np.save(temp, array, allow_pickle=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _single_row_rf(trials):
    if "Square_PositionY" not in (trials.dtype.names or ()):
        return False
    return np.unique(trials["Square_PositionY"]).size == 1


def generate_grey_baseline(session_dir, probes, recording_start_s, *, mode="always", trials=None):
    """Write grey-reference NPYs. Auto prepares single-row RF sessions and off skips I/O."""
    if mode == "off":
        return ()
    if mode not in ("auto", "always"):
        raise ValueError("grey reference mode must be 'auto', 'always', or 'off'")

    session = Path(session_dir)
    date, session_id = session.name.rsplit("_", 1)
    data = session / "data"
    if trials is None:
        trials = loadmat(session / f"{date}.mat", squeeze_me=True, variable_names=["trials"])["trials"]
    trials = trials.reshape(-1)
    if mode == "auto" and not _single_row_rf(trials):
        return ()

    boundaries = np.load(data / "on_list_times.npy", allow_pickle=False).reshape(-1)
    if len(boundaries) != len(trials) + 1:
        raise ValueError("on_list_times.npy must contain one onset per trial and a terminal boundary")
    initial = float(np.asarray(trials["Initialization_Screen"][0]).item())
    # The last boundary is supplied by the notebook, not measured at stimulus onset.
    edges = grey_window_edges(boundaries[:-1], initial, recording_start_s)
    outputs = {data / "rf_grey_window_edges.npy": edges}
    for probe in probes:
        probe_data = data / f"probe{probe}"
        sorting = session / "kilosort" / f"Probe{probe}" / f"kilosort_{session_id}"
        times = np.load(probe_data / "adc_spike_time.npy", mmap_mode="r")
        clusters = np.load(sorting / "spike_clusters.npy", mmap_mode="r")
        outputs[probe_data / "rf_grey_baseline.npy"] = grey_rate_table(times, clusters, edges)
    for path, values in outputs.items():
        _save_array(path, values)
    return tuple(outputs)


def select_grey_baseline(table, unit_ids):
    """Align notebook rows by Kilosort ID, independent of table or RF map order."""
    table = np.asarray(table, dtype=float)
    if table.ndim != 2 or table.shape[1] != 3 or not np.isfinite(table).all():
        raise ValueError("grey reference requires finite rows [unit ID, mean Hz, SD Hz]")
    ids = table[:, 0]
    if np.any(ids != np.floor(ids)) or len(np.unique(ids)) != len(ids) or np.any(table[:, 1:] < 0):
        raise ValueError("grey reference needs unique integer unit IDs and nonnegative rates")
    row_for_id = {int(uid): i for i, uid in enumerate(ids)}
    missing = [int(uid) for uid in unit_ids if uid not in row_for_id]
    if missing:
        raise ValueError(f"grey reference lacks RF unit IDs {missing}")
    return table[[row_for_id[uid] for uid in unit_ids], 1:]

