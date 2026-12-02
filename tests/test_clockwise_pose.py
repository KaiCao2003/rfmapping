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
