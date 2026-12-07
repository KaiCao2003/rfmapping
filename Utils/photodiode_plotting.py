"""Draw the three panels of a prepared periodic-stimulus timing diagnostic."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

from Utils.plotting import LIGHT_PLOT_STYLE


def _draw_adc(axis, window, threshold, colors):
    # Give the rasterizer short paths while retaining every raw sample and connecting segment.
    samples = np.column_stack((window["time"], window["adc"]))
    chunk = 1024
    paths = [samples[i:i + chunk + 1] for i in range(0, len(samples), chunk)]
    axis.add_collection(LineCollection(paths, colors="C0", linewidths=.9, label="Raw ADC"))
    axis.autoscale_view()
    axis.axhline(threshold, color="0.35", linewidth=.9, linestyle="--", label="Edge threshold")
    for direction, marker in (("rising", "^"), ("falling", "v")):
        axis.scatter(*window["retained"][direction], color=colors["retained"], marker=marker,
                     s=55, zorder=5, label=f"Retained {direction} edge")
    for direction, marker in (("rising", "^"), ("falling", "v")):
        axis.scatter(*window["deleted"][direction], facecolors="none", edgecolors=colors["deleted"],
                     linewidths=1.6, marker=marker, s=70, zorder=6, label=f"Deleted {direction} edge")
    for i, edge in enumerate(window["inferred"]):
        axis.axvline(edge, color=colors["inferred"], linewidth=1., linestyle=":", alpha=.9,
                     label="Inferred edge or boundary (not measured)" if i == 0 else None)
    axis.scatter(window["inferred"], np.full(len(window["inferred"]), threshold),
                 facecolors="white", edgecolors=colors["inferred"], linewidths=1.4, marker="D", s=42, zorder=7)
    axis.set_ylabel("ADC value")
    axis.grid(axis="x", alpha=.2)


def _draw_digital(axis, window, colors):
    digital = window["digital"]
    # A step trace is fully determined by its endpoints and state changes.
    keep = np.ones(len(digital), dtype=bool)
    keep[1:-1] = digital[1:-1] != digital[:-2]
    axis.step(window["time"][keep], digital[keep], where="post", color="0.15",
              linewidth=1.2, label="Measured clean DI")
    if window["export_state"] is not None:
        axis.step(*window["export_state"], where="post", color=colors["inferred"],
                  linewidth=1.5, linestyle="--", alpha=.9, label="Logical export DI")
    for edges, color, width, style, alpha in (
        (window["retained"]["times"], colors["retained"], .8, "-", .35),
        (window["deleted"]["times"], colors["deleted"], .9, "--", .65),
        (window["inferred"], colors["inferred"], .9, ":", .75),
    ):
        axis.vlines(edges, 0, 1, transform=axis.get_xaxis_transform(),
                    colors=color, linewidths=width, linestyles=style, alpha=alpha)
    axis.set(ylim=(-.15, 1.15), xlim=window["bounds"], xlabel="ADC timestamp (seconds)",
             ylabel="Clean DI" if window["export_state"] is None else "Measured / logical DI")
    axis.set_yticks([0, 1], labels=["LOW", "HIGH"])
    axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    axis.grid(axis="x", alpha=.2)


@plt.rc_context(LIGHT_PLOT_STYLE)
def plot_timing_window(window, event, *, title, threshold, colors):
    figure = plt.figure(figsize=(16, 6))
    grid = figure.add_gridspec(2, 2, width_ratios=[4, 1.35], height_ratios=[3, 1])
    adc = figure.add_subplot(grid[0, 0])
    digital = figure.add_subplot(grid[1, 0], sharex=adc)
    intervals = figure.add_subplot(grid[:, 1])
    figure.suptitle(title)
    for edge in (event["highlight_start_time_seconds"], event["highlight_end_time_seconds"]):
        for axis in (adc, digital):
            axis.axvline(edge, color=event["highlight_color"], linewidth=.8, linestyle="--", alpha=.45)
    _draw_adc(adc, window, threshold, colors)
    _draw_digital(digital, window, colors)
    intervals.axhline(window["typical_ms"], color=colors["normal"], linewidth=1.,
                      linestyle="--", label="Typical interval")
    intervals.plot(*window["intervals"], color="0.55", linewidth=.8)
    intervals.scatter(*window["normal"], color=colors["normal"], s=24, label="Normal")
    intervals.scatter(*window["abnormal"], color=colors["abnormal"], marker="x", s=45, label="Abnormal")
    intervals.set(title=event.get("interval_title", "Final intervals in window"),
                  xlabel="Final interval index", ylabel="Interval (ms)")
    intervals.grid(alpha=.2)
    figure.tight_layout()
    return figure
