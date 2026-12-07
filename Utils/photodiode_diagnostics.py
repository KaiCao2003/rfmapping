"""Prepare the measured and inferred edges shown in periodic-stimulus timing previews."""

from dataclasses import dataclass

import numpy as np


@dataclass
class TimingTrace:
    times: np.ndarray
    adc: np.ndarray
    digital: np.ndarray
    retained_indices: np.ndarray
    retained_directions: np.ndarray
    deleted_indices: np.ndarray
    deleted_directions: np.ndarray
    inferred_times: np.ndarray
    export_times: np.ndarray
    export_directions: np.ndarray
    intervals: np.ndarray


def _event(title, start, end, context, color, label, **detail):
    return {
        "title": title,
        "window_start_time_seconds": start - context, "window_end_time_seconds": end + context,
        "highlight_start_time_seconds": start, "highlight_end_time_seconds": end,
        "highlight_color": color, "highlight_label": label, **detail,
    }


def edit_events(trace, removed_high_edges, gap_repairs, long_intervals, *, context, colors):
    events = []
    runs = trace.times[removed_high_edges].reshape(-1, 2)
    first = 0
    while first < len(runs):
        start = runs[first, 0]
        # Limit each group to one context span so individual edges remain visible.
        stop = max(first + 1, runs[:, 1].searchsorted(start + context, side="right"))
        end = runs[stop - 1, 1]
        if stop == first + 1:
            title = f"DELETE short HIGH run {stop}: 2 measured edges, {(end - start) * 1000:.3f} ms"
        else:
            title = f"DELETE short HIGH runs {first + 1}–{stop}: {2 * (stop - first)} measured edges"
        events.append(_event(
            title, start, end, context, colors["deleted"], "Removed HIGH runs",
        ))
        first = stop
    for number, repair in enumerate(gap_repairs, 1):
        observed, expected = repair["observed_interval_count"], repair["expected_interval_count"]
        title = (f"REPLACE gap {number}: {observed} -> {expected} intervals; "
                 f"delete {observed - 1} measured, infer {expected - 1}, net "
                 f"{repair['net_transition_count_change']:+d}")
        events.append(_event(
            title, trace.times[repair["left_anchor_sample_index"]],
            trace.times[repair["right_anchor_sample_index"]], context,
            colors["inferred"], "Interpolated anchor span",
        ))
    for number, index in enumerate(long_intervals, 1):
        start, end = trace.export_times[index:index + 2]
        events.append(_event(
            f"PRESERVE long gap {number}: {end - start:.6f} s; no interpolation",
            start, end, context, colors["abnormal"], "Preserved gap",
        ))
    return events


def boundary_events(trace, measured_edges, trim_start, trim_end, *, context, support_count, color):
    events = []
    if trim_start:
        events.append(_event(
            f"TRIM START: remove {trim_start} measured edges; old first -> revised first",
            measured_edges[0], trace.export_times[0], context, color, "Removed start span",
            interval_indices=np.arange(support_count), interval_title="First post-trim intervals",
        ))
    boundary = trace.export_times[-1]
    end_detail = {
        "interval_indices": np.arange(len(trace.intervals) - support_count, len(trace.intervals)),
        "interval_title": "Last post-trim intervals including final boundary",
        "additional_inferred_edge_times": np.array([boundary]),
    }
    if trim_end:
        events.append(_event(
            f"TRIM END OVERVIEW: remove {trim_end} measured edges; revised final boundary -> old last",
            boundary, measured_edges[-1], context, color, "Removed end span", **end_detail,
        ))
    measured, inferred = ("rising" if sign == 1 else "falling" for sign in trace.export_directions[-2:])
    # The final boundary detail uses a centered window and highlights its right half.
    detail = _event(
        f"FINAL BOUNDARY DETAIL: measured {measured} -> synthetic {inferred}; "
        f"{trace.intervals[-1] * 1000:.3f} ms", boundary, boundary, context,
        color, "Outside exported trial block", show_export_digital_state=True, **end_detail,
    )
    detail["highlight_end_time_seconds"] = boundary + context
    events.append(detail)
    return events


def _visible_edges(trace, indices, directions, first, stop):
    visible = (indices >= first) & (indices < stop)
    indices, directions = indices[visible], directions[visible]
    rising, falling = indices[directions == 1], indices[directions == -1]
    return {
        "times": trace.times[indices],
        "rising": (trace.times[rising], trace.adc[rising]),
        "falling": (trace.times[falling], trace.adc[falling]),
    }


def _export_state(trace, start, end):
    first = trace.export_times.searchsorted(start)
    stop = trace.export_times.searchsorted(end, side="right")
    before = trace.export_directions[first - 1] == 1 if first else trace.export_directions[0] == -1
    states = np.r_[before, trace.export_directions[first:stop] == 1].astype(np.int8)
    return np.r_[start, trace.export_times[first:stop], end], np.r_[states, states[-1]]


def prepare_timing_window(trace, event, *, typical_interval_s, tolerance):
    """Select the raw samples, edge markers and interval series for one event."""
    start, end = event["window_start_time_seconds"], event["window_end_time_seconds"]
    first = trace.times.searchsorted(start)
    stop = trace.times.searchsorted(end, side="right")
    inferred = np.r_[trace.inferred_times, event.get("additional_inferred_edge_times", [])]
    indices = event.get("interval_indices")
    if indices is None:
        indices = np.flatnonzero((trace.export_times[:-1] >= start) & (trace.export_times[1:] <= end))
    seconds = trace.intervals[indices]
    abnormal = abs(seconds - typical_interval_s) > tolerance * typical_interval_s
    ms = seconds * 1000
    return {
        "bounds": (start, end), "time": trace.times[first:stop], "adc": trace.adc[first:stop],
        "digital": trace.digital[first:stop].astype(np.int8),
        "retained": _visible_edges(trace, trace.retained_indices, trace.retained_directions, first, stop),
        "deleted": _visible_edges(trace, trace.deleted_indices, trace.deleted_directions, first, stop),
        "inferred": inferred[(inferred >= start) & (inferred <= end)],
        "export_state": _export_state(trace, start, end) if event.get("show_export_digital_state") else None,
        "intervals": (indices, ms), "normal": (indices[~abnormal], ms[~abnormal]),
        "abnormal": (indices[abnormal], ms[abnormal]), "typical_ms": typical_interval_s * 1000,
    }
