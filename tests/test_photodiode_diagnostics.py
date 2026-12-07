import numpy as np

from Utils.photodiode_diagnostics import TimingTrace, boundary_events, edit_events, prepare_timing_window


def test_terminal_boundary_is_inferred_and_raw_samples_remain_inclusive():
    time = np.arange(7, dtype=float)
    trace = TimingTrace(
        times=time, adc=time * .1, digital=np.array([0, 1, 1, 0, 0, 0, 0]),
        retained_indices=np.array([1, 3]), retained_directions=np.array([1, -1]),
        deleted_indices=np.array([], dtype=int), deleted_directions=np.array([], dtype=int),
        inferred_times=np.array([]), export_times=np.array([1., 3., 5.]),
        export_directions=np.array([1, -1, 1]), intervals=np.array([2., 2.]),
    )
    [event] = boundary_events(trace, np.array([1., 3.]), 0, 0, context=2.,
                              support_count=2, color="red")
    window = prepare_timing_window(trace, event, typical_interval_s=2., tolerance=.1)
    np.testing.assert_array_equal(window["time"], [3, 4, 5, 6])
    np.testing.assert_array_equal(window["retained"]["falling"][0], [3])
    np.testing.assert_array_equal(window["inferred"], [5])
    np.testing.assert_array_equal(window["export_state"][0], [3, 3, 5, 7])
    np.testing.assert_array_equal(window["export_state"][1], [1, 0, 1, 1])
    np.testing.assert_array_equal(window["normal"][0], [0, 1])
    assert window["abnormal"][0].size == 0


def test_grouped_short_pulses_keep_both_edges_and_all_raw_samples():
    time = np.arange(22, dtype=float)
    deleted = np.array([2, 3, 4, 5, 13, 14])
    trace = TimingTrace(
        times=time, adc=time, digital=np.zeros(len(time), dtype=bool),
        retained_indices=np.array([], dtype=int), retained_directions=np.array([], dtype=int),
        deleted_indices=deleted, deleted_directions=np.tile([1, -1], 3),
        inferred_times=np.array([]), export_times=time, export_directions=np.tile([1, -1], 11),
        intervals=np.diff(time),
    )
    events = edit_events(trace, deleted, [], [], context=3., colors={"deleted": "red"})
    assert [(e["highlight_start_time_seconds"], e["highlight_end_time_seconds"]) for e in events] == [
        (2., 5.), (13., 14.),
    ]
    windows = [prepare_timing_window(trace, e, typical_interval_s=1., tolerance=.1) for e in events]
    np.testing.assert_array_equal(np.concatenate([w["deleted"]["times"] for w in windows]), time[deleted])
    np.testing.assert_array_equal(windows[0]["adc"], time[:9])


def test_dense_plot_preserves_adc_samples_and_digital_transition_times():
    from matplotlib import pyplot as plt
    from Utils.photodiode_plotting import plot_timing_window

    times = np.arange(6000) / 30_000
    adc = np.arange(len(times), dtype=np.int16) % 7
    edges = np.array([200, 3200])
    digital = (times >= times[edges[0]]) & (times < times[edges[1]])
    trace = TimingTrace(
        times=times, adc=adc, digital=digital, retained_indices=edges, retained_directions=np.array([1, -1]),
        deleted_indices=np.array([], dtype=int), deleted_directions=np.array([], dtype=int),
        inferred_times=np.array([]), export_times=np.r_[times[edges], times[-1]],
        export_directions=np.array([1, -1, 1]), intervals=np.diff(np.r_[times[edges], times[-1]]),
    )
    [event] = boundary_events(trace, times[edges], 0, 0, context=times[-1], support_count=2, color="red")
    window = prepare_timing_window(trace, event, typical_interval_s=.1, tolerance=.2)
    colors = dict(retained="green", deleted="red", inferred="purple", normal="green", abnormal="red")
    fig = plot_timing_window(window, event, title="Final boundary", threshold=3., colors=colors)
    try:
        segments = next(c for c in fig.axes[0].collections if c.get_label() == "Raw ADC").get_segments()
        assert len(segments) > 1
        for left, right in zip(segments, segments[1:]):
            np.testing.assert_array_equal(left[-1], right[0])
        samples = np.concatenate([segments[0], *(s[1:] for s in segments[1:])])
        np.testing.assert_array_equal(samples, np.column_stack((times, adc)))
        step = next(line for line in fig.axes[1].lines if line.get_label() == "Measured clean DI")
        np.testing.assert_array_equal(step.get_xdata(), times[[0, *edges, -1]])
        np.testing.assert_array_equal(step.get_ydata(), [0, 1, 0, 0])
    finally:
        plt.close(fig)
