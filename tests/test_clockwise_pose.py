import numpy as np
import pytest
from RF.clockwise_pose import align_camera_rows, clockwise_stimulus_arc, clockwise_trial_pose


def test_independent_screen_and_head_origins_and_turn_direction():
    cal = dict(screen_center=10., screen_diamter=20.)
    center, width = clockwise_stimulus_arc(np.array([0., 0., 174.]), 12.,
                                           np.array([30., 120., 24.]), np.zeros((3, 2)), cal, 40.)
    np.testing.assert_allclose(center, [0., -90., -180.])
    np.testing.assert_allclose(width, 12.)


def test_eye_rotates_in_world_xy_before_temporal_interpolation():
    cal = dict(screen_center=10., screen_diamter=20., screen_bottom_center=[1., 2.],
               hp_to_eye_center=[2., 1.])
    t = np.array([.01, .02])
    h, eye, valid = clockwise_trial_pose(np.array([0., .015, .021]), t, np.arange(2),
                                          np.array([0., 90.]), np.tile([1., 2.], (2, 1)), cal, 100.)
    np.testing.assert_array_equal(valid, [False, True, False])
    np.testing.assert_allclose(h[1], 45.)
    np.testing.assert_allclose(eye[1], [.5, 1.5])
    assert np.isnan(eye[[0, 2]]).all()


def test_heading_wraps_and_unobserved_intervals_are_missing():
    cal = dict(screen_center=0., screen_diamter=20., screen_bottom_center=[0., 0.],
               hp_to_eye_center=[0., 0.])
    h, _, valid = clockwise_trial_pose(np.array([.005, .015, .04]), np.array([0., .01, .02, .06]),
                    np.array([0, 1, 3, 4]), np.array([359., 1., 2., 3.]), np.zeros((4, 2)), cal, 0.)
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_allclose(h[0], 0.)
    with pytest.raises(ValueError, match="verified row clock"):
        align_camera_rows(np.arange(10), np.arange(5))


def test_saved_head_xy_uses_onset_headplate_and_preserves_existing_pose(tmp_path, monkeypatch):
    import json
    from scipy.io import loadmat
    from RF import clockwise_pose

    session = tmp_path / "261006" / "261006_10"
    config_dir = session / "data" / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "config_used.yaml").write_text('{"input": {"rigid_body": "hp4"}}')
    calibration = dict(screen_center=45., screen_diamter=20., screen_bottom_center=[10., 20., 0.],
                       hp_to_eye_center=[-4., 0., 0.])
    cal_file = session / "261006.calib"
    cal_file.write_text(json.dumps(calibration))
    times = np.arange(5) * .01
    edges = times + .005
    positions = np.array([[9., 20.], [13., 24.], [19., 20.], [22., 20.], [23., 20.]])
    frames = np.arange(5)
    tracking = (frames, np.zeros(5), positions, 45.)
    monkeypatch.setattr(clockwise_pose, "trial_columns", lambda _: (np.zeros(4), np.zeros(4),
                        np.full(4, 12.), np.ones(4)))
    pose = clockwise_pose.build_trial_pose(session, edges, times, cal_file, tracking=tracking,
                                           trial_mask=np.array([True, False, True, True]))
    np.testing.assert_array_equal(pose["trialValid"], [True, False, True, True])
    # The first head is one unit right and two up in Motive. The last two are outside the radius.
    np.testing.assert_allclose(pose["headXYvs"], [[1, -2], [np.nan, np.nan],
                                                   [np.nan, np.nan], [np.nan, np.nan]])
    np.testing.assert_allclose(pose["eyeXY"][0], [-3., 2.])

    expected = pose.pop("headXYvs")
    pose["extraTrialLabels"] = np.arange(4, dtype=np.uint16)
    original, upgraded = session / "old.mat", session / "new.mat"
    clockwise_pose.save_trial_pose(original, pose)
    monkeypatch.setattr(clockwise_pose, "_load_head_xy", lambda *_: (frames, positions))
    clockwise_pose.add_head_xy_to_pose(session, original, times, upgraded)
    old = loadmat(original, mat_dtype=True)
    new = loadmat(upgraded, mat_dtype=True)
    assert new.keys() == old.keys() | {"headXYvs"}
    for key in old:
        if not key.startswith("__"):
            assert old[key].dtype == new[key].dtype
            np.testing.assert_array_equal(old[key], new[key])
    np.testing.assert_allclose(new["headXYvs"], expected)
