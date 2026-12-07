import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pynapple as nap
from scipy.optimize import brentq
from scipy.special import i0e, i1e
from tqdm import tqdm

from Utils.statistic_utils import mean_resultant_length, rayleigh_test


HD_RAW_BIN_COUNT = 180
HD_CLASSIFICATION_BIN_COUNT = 30
RAYLEIGH_ALPHA = 0.01
SHUFFLE_ALPHA = 0.01
HD_KAPPA_CUTOFF = 0.25


def _json_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def von_mises_kappa(rates, angles_rad):
    """Moment-matched concentration of a complete occupancy-corrected rate curve.

    Solve I1(kappa)/I0(kappa) = R without smoothing or baseline removal.
    Unmeasured directions and zero firing leave concentration undefined.
    """
    rates = np.asarray(rates, dtype=float)
    if not np.all(np.isfinite(rates)) or np.any(rates < 0):
        return np.nan
    total = np.sum(rates)
    if total == 0:
        return np.nan
    resultant = float(np.clip(abs(np.sum(rates * np.exp(1j * angles_rad))) / total, 0, 1))
    if resultant < np.finfo(float).eps:
        return 0.0
    if resultant == 1:
        return np.inf
    return brentq(lambda kappa: i1e(kappa) / i0e(kappa) - resultant,
                  0, 1 / (1 - resultant), xtol=1e-12)


def classify_hd(tuning_curves, kappa_cutoff=HD_KAPPA_CUTOFF, *, refresh_significance=True):
    """Explicitly classify curves in place using their existing significance tests.

    Kappa uses the raw 180-bin rates, independently of the 30-bin significance
    tests. An unbounded concentration passes the cutoff and is stored as null
    in JSON; kappa_pass distinguishes it from an unavailable concentration.
    This does not recompute p values or save the result to disk.
    """
    unit_data = tuning_curves["unit_data"]
    rates = np.asarray(tuning_curves["firing_rate_hz"], dtype=float)
    occupancy = np.asarray(tuning_curves["occupancy_time_s"], dtype=float)
    edges = np.asarray(tuning_curves["angle_bin_edges_deg"], dtype=float)
    angles_rad = np.deg2rad((edges[:-1] + edges[1:]) / 2)
    complete_coverage = np.all(np.isfinite(occupancy) & (occupancy > 0))
    kappas = [von_mises_kappa(curve, angles_rad) if complete_coverage else np.nan
              for curve in rates]
    kappa_pass = [None if np.isnan(kappa) else bool(kappa >= kappa_cutoff)
                  for kappa in kappas]
    classes = []
    for rayleigh_p, shuffle_p, passes_kappa in zip(
        unit_data["rayleigh_p"], unit_data["shuffle_p"], kappa_pass, strict=True,
    ):
        if (rayleigh_p is None or shuffle_p is None
                or not np.isfinite(rayleigh_p) or not np.isfinite(shuffle_p)):
            classes.append(None)
            continue
        significance_count = int(rayleigh_p <= RAYLEIGH_ALPHA) + int(shuffle_p <= SHUFFLE_ALPHA)
        classes.append(3 if significance_count == 2 and passes_kappa else significance_count)
    if refresh_significance:
        for field, p_values, cutoff in (
            ("rayleigh_significant", unit_data["rayleigh_p"], RAYLEIGH_ALPHA),
            ("shuffle_significant", unit_data["shuffle_p"], SHUFFLE_ALPHA),
        ):
            unit_data[field] = [
                bool(p <= cutoff) if p is not None and np.isfinite(p) else None for p in p_values
            ]
        tuning_curves["metadata"]["classification"].update(
            rayleigh_alpha=RAYLEIGH_ALPHA, shuffle_alpha=SHUFFLE_ALPHA,
        )
    unit_data.update({
        "hd_class": classes,
        "von_mises_kappa": [_json_float(kappa) for kappa in kappas],
        "kappa_pass": kappa_pass,
    })
    tuning_curves["metadata"]["classification"].update({
        "method": "occupancy_adjusted_rayleigh_circular_shift_von_mises_v2",
        "class_0": "neither significance test passed",
        "class_1": "exactly one significance test passed",
        "class_2": "rayleigh and shuffle significant; kappa cutoff not passed or unavailable",
        "class_3": "rayleigh and shuffle significant; von Mises kappa >= cutoff",
        "class_null": "one or both significance tests unavailable",
        "kappa_cutoff": float(kappa_cutoff),
        "kappa_method": "I1(kappa)/I0(kappa) = abs(sum(rate * exp(1j * theta))) / sum(rate)",
        "kappa_num_angle_bins": HD_RAW_BIN_COUNT,
        "kappa_rate_processing": "occupancy corrected; no smoothing or baseline subtraction",
        "kappa_null": "unavailable when kappa_pass is null; unbounded concentration when kappa_pass is true",
    })
    return tuning_curves


def save_hd_unit_lists(tuning_curves, directory):
    """Save exact class-1, class-2, and class-3 IDs next to the tuning curves."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(tuning_curves["unit_id"], dtype=np.int64)
    classes = np.asarray(tuning_curves["unit_data"]["hd_class"], dtype=object)
    for label in (1, 2, 3):
        path = directory / f"hd_cells_{label}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.sort(ids[classes == label]))
        temporary.replace(path)


@dataclass(frozen=True)
class HeadingCounts:
    unit_ids: np.ndarray
    angle_edges: np.ndarray
    spike_counts: np.ndarray
    occupancy_samples: np.ndarray
    sampling_rate_hz: float

    @property
    def occupancy_seconds(self):
        return self.occupancy_samples / self.sampling_rate_hz

    @property
    def firing_rates(self):
        seconds = self.occupancy_seconds
        return np.divide(self.spike_counts, seconds,
                         out=np.full(self.spike_counts.shape, np.nan), where=seconds > 0)

    def rebin(self, bins):
        """Pool counts and exposure before computing a coarser rate."""
        width = self.occupancy_samples.size // bins
        return HeadingCounts(
            self.unit_ids, self.angle_edges[::width],
            self.spike_counts.reshape(len(self.unit_ids), bins, width).sum(axis=2),
            self.occupancy_samples.reshape(bins, width).sum(axis=1), self.sampling_rate_hz,
        )


def load_good_spikes(base_dir, kilosort_dir, probe_name, adc_time_origin_s):
    """Read good clusters on the same ADC-relative clock as the camera."""
    labels = pd.read_csv(kilosort_dir / "cluster_KSLabel.tsv", sep="\t")
    good_ids = labels.loc[labels["KSLabel"].str.lower() == "good", "cluster_id"]
    times = np.load(base_dir / "data" / f"probe{probe_name}" / "adc_spike_time.npy", mmap_mode="r").reshape(-1)
    clusters = np.load(kilosort_dir / "spike_clusters.npy", mmap_mode="r").reshape(-1)
    if times.shape != clusters.shape:
        raise ValueError("ADC spike times and Kilosort cluster IDs must align")
    keep = np.isin(clusters, good_ids)
    clusters = clusters[keep]
    times = np.asarray(times[keep], dtype=float) - adc_time_origin_s
    order = np.argsort(clusters, kind="stable")
    unit_ids, first = np.unique(clusters[order], return_index=True)
    grouped_times = np.split(times[order], first[1:])
    return nap.TsGroup({int(unit): nap.Ts(t=spikes, time_units="s")
                        for unit, spikes in zip(unit_ids, grouped_times)})


def _pose_epochs(heading, interval_pairs):
    from Utils.kilosort_utils import convert_time_list_to_nap_tsd

    requested = convert_time_list_to_nap_tsd(interval_pairs, return_in_list=False)
    epochs = requested.intersect(heading.time_support)
    # Clipping the edge of an interval can leave duration but no camera frame.
    has_frame = heading.count(ep=epochs).values > 0
    if not has_frame.any():
        raise ValueError("Selected epochs contain no valid head-direction samples.")
    return epochs[has_frame]


def count_headings(spikes, heading, epochs, sampling_rate_hz, *, bins=HD_RAW_BIN_COUNT):
    """Return native spike counts and camera exposure on the same angular grid."""
    counts = nap.compute_tuning_curves(
        data=spikes, features=heading, bins=bins, epochs=epochs,
        range=(0, 360), return_counts=True, fs=sampling_rate_hz,
    ).transpose("unit", ...)
    sampling_rate = float(counts.attrs["fs"])
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Camera sampling rate must be finite and positive.")
    return HeadingCounts(
        np.asarray(counts.coords["unit"], dtype=np.int64),
        np.asarray(counts.attrs["bin_edges"][0], dtype=float),
        np.asarray(counts.values, dtype=np.int64),
        np.asarray(counts.attrs["occupancy"], dtype=np.int64).reshape(-1),
        sampling_rate,
    )


def _direction_tests(counts, spikes, heading, epochs, num_shuffle, shuffle_seed):
    from Utils import kilosort_utils

    centers = (counts.angle_edges[:-1] + counts.angle_edges[1:]) / 2
    radians = np.deg2rad(centers)
    cosine, sine = np.cos(radians), np.sin(radians)
    starts, ends = np.asarray(epochs.start), np.asarray(epochs.end)
    epoch_clock = np.r_[0., np.cumsum(ends - starts)]
    segments = kilosort_utils._flatten_feature_segments(heading, epochs)
    exposure = counts.occupancy_seconds
    shuffle_exposure = np.maximum(counts.occupancy_samples, 1)
    shuffle = kilosort_utils._compute_shuffle_r_numba or kilosort_utils._compute_shuffle_r_numpy
    rng = np.random.default_rng(shuffle_seed)

    # Column order is part of the saved .tc contract. classify_hd fills the significance flags.
    fields = ("rate_mvl", "spike_angle_mrl", "rayleigh_score", "rayleigh_p",
              "rayleigh_significant", "shuffle_p", "shuffle_significant")
    stats = {field: [None] * len(counts.unit_ids) for field in fields}
    # Silent units retain their row with undefined statistics and consume no RNG draws.
    active_rows = np.flatnonzero(counts.spike_counts.any(axis=1))
    rates = counts.firing_rates
    visited = counts.occupancy_samples > 0
    basis = np.exp(1j * radians[visited])
    for row in tqdm(active_rows, desc="Classifying HD cells", unit="unit"):
        unit_rates = rates[row, visited]
        rate_mvl = float(np.clip(np.abs(np.sum(unit_rates * basis)) / unit_rates.sum(), 0., 1.))
        unit_spikes = spikes[int(counts.unit_ids[row])].restrict(epochs)
        rayleigh_score, rayleigh_p = rayleigh_test(counts.spike_counts[row], exposure, centers)
        stats["rate_mvl"][row] = rate_mvl
        stats["spike_angle_mrl"][row] = _json_float(mean_resultant_length(unit_spikes.value_from(heading).values))
        stats["rayleigh_score"][row] = _json_float(rayleigh_score)
        stats["rayleigh_p"][row] = _json_float(rayleigh_p)
        if num_shuffle:
            compressed = kilosort_utils._compress_times_to_epoch_clock(
                unit_spikes, epochs, epoch_clock)
            shifts = rng.uniform(0, epoch_clock[-1], size=num_shuffle)
            null = shuffle(compressed, shifts, epoch_clock[-1], starts, epoch_clock,
                           *segments, counts.angle_edges, shuffle_exposure, cosine, sine)
            if not np.isfinite(null).all():
                raise ValueError(f"Non-finite shuffle statistics for unit {counts.unit_ids[row]}")
            stats["shuffle_p"][row] = float((1 + np.count_nonzero(null >= rate_mvl)) / (num_shuffle + 1))
    return stats


def calculate_hd_tuning(spikes, heading, interval_pairs, *, acquisition, num_shuffle,
                        shuffle_seed, classification_bins, kappa_cutoff, feature_fs_hz, metadata=None):
    """Calculate raw tuning and significance from loaded spikes and camera headings."""
    classification_bins = min(HD_RAW_BIN_COUNT, classification_bins)
    if classification_bins < 1 or HD_RAW_BIN_COUNT % classification_bins:
        raise ValueError("Classification bins must be positive and divide the raw angle bins.")
    epochs = _pose_epochs(heading, interval_pairs)
    heading = heading.restrict(epochs)
    native = count_headings(spikes, heading, epochs, feature_fs_hz)
    stats = _direction_tests(native.rebin(classification_bins), spikes, heading, epochs,
                             num_shuffle, shuffle_seed)
    output_metadata = {
        **acquisition,
        "timebase": "open_ephys_adc_t0_relative_seconds",
        "angle_convention_note": (
            "head_direction_deg follows the input JSON angle convention; "
            "tuning-curve generation only applies modulo 360."
        ),
        "num_angle_bins": HD_RAW_BIN_COUNT,
        "feature_fs_hz": native.sampling_rate_hz,
        "epoch_intervals_s": np.asarray(interval_pairs, dtype=float).tolist(),
        "valid_pose_intervals_s": epochs.values.tolist(),
        "classification": {
            "num_angle_bins": int(classification_bins),
            "rayleigh_test": (
                "Poisson cos/sin score test with log occupancy-time offset; "
                "chi-square with 2 degrees of freedom"
            ),
            "num_shuffle": int(num_shuffle),
            "shuffle_seed": int(shuffle_seed),
        },
    }
    if metadata:
        conflicting = sorted(output_metadata.keys() & metadata.keys())
        if conflicting:
            raise ValueError(
                "metadata cannot override computed tuning-curve fields: "
                + ", ".join(conflicting)
            )
        output_metadata.update(metadata)

    curves = {
        "metadata": output_metadata,
        "angle_bin_edges_deg": native.angle_edges.tolist(),
        "occupancy_samples": native.occupancy_samples.tolist(),
        "occupancy_time_s": native.occupancy_seconds.tolist(),
        "unit_id": native.unit_ids.tolist(),
        "spike_counts": native.spike_counts.tolist(),
        "firing_rate_hz": [[_json_float(value) for value in row] for row in native.firing_rates],
        "unit_data": stats,
    }
    return classify_hd(curves, kappa_cutoff=kappa_cutoff)


def save_hd_tuning(tuning_curves, path):
    """Save the native curve table and the three class-specific unit lists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(tuning_curves, indent=2, allow_nan=False))
    temporary.replace(path)
    save_hd_unit_lists(tuning_curves, path.parent)


def tuning_curve(
    base_dir,
    kilosort_dir,
    probe_name,
    interval_pairs,
    HD_tsd,
    adc_time_origin_s,
    num_of_bins_in_hd,
    num_shuffle,
    shuffle_seed,
    *,
    is_save: bool = False,
    save_path: str | Path | None = None,
    metadata: dict | None = None,
    timestamp_reference: str = "saved_camera_timestamps",
    feature_fs_hz: float | None = None,
    classification_bins: int = HD_CLASSIFICATION_BIN_COUNT,
    kappa_cutoff: float = HD_KAPPA_CUTOFF,
) -> dict:
    """Generate head-direction tuning for one session and probe."""
    if num_of_bins_in_hd != HD_RAW_BIN_COUNT:
        raise ValueError(f"The GUI tuning-curve contract requires exactly {HD_RAW_BIN_COUNT} angle bins.")
    base_dir, kilosort_dir = Path(base_dir), Path(kilosort_dir)
    spikes = load_good_spikes(base_dir, kilosort_dir, probe_name, adc_time_origin_s)
    acquisition = {
        "session": base_dir.name, "probe": probe_name, "kilosort_dir": str(kilosort_dir),
        "adc_time_origin_raw_s": float(adc_time_origin_s), "timestamp_reference": timestamp_reference,
    }
    curves = calculate_hd_tuning(
        spikes, HD_tsd, interval_pairs, acquisition=acquisition, num_shuffle=num_shuffle,
        shuffle_seed=shuffle_seed, classification_bins=classification_bins,
        kappa_cutoff=kappa_cutoff, feature_fs_hz=feature_fs_hz, metadata=metadata,
    )
    if is_save:
        path = save_path if save_path is not None else base_dir / "data" / "tuning_curves" / f"Probe{probe_name}" / "tuning_curves.tc"
        save_hd_tuning(curves, path)
    return curves
