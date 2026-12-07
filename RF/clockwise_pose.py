"""Trial-onset clockwise RF azimuth and planar head and eye positions in Motive units."""
import csv
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os

import numpy as np
from scipy.io import loadmat, savemat


def _load_head_xy(session, body):
    import pandas as pd

    day = session.parent.name
    with (session / f"{day}.csv").open() as fp:
        header = list(islice(csv.reader(fp), 8))
    columns = list(zip(header[2], header[3], header[6], header[7]))
    xy = [columns.index(("Rigid Body", body, "Position", axis)) for axis in "XY"]
    table = pd.read_csv(session / f"{day}.csv", skiprows=8, header=None, usecols=[0, *xy])
    return table[0].to_numpy(), table[xy].to_numpy(dtype=float)


def load_tracking(session):
    import yaml

    session = Path(session)
    config = yaml.safe_load((session / "data/config/config_used.yaml").read_text())
    hd = config["output"]["head_direction"]
    if not (config["vertical_axis"].upper() == "Z" and hd["xyz"] and hd["is_clockwise"]):
        raise ValueError("RF geometry requires saved clockwise, Z-up Motive head direction.")
    body = config["input"]["rigid_body"]
    saved = json.loads((session / "data/processed/head_direction.json").read_text())[body]
    heading = np.asarray(saved["head_direction_deg"], dtype=float)
    frames, head_xy = _load_head_xy(session, body)
    if len(heading) != len(frames):
        raise ValueError("Head direction and Motive CSV must have matching frame rows.")
    if not np.array_equal(frames, saved["frames"]):
        raise ValueError("Head direction and Motive CSV contain different frame IDs.")
    world_zero = float(hd["reference_forward_world_deg"] - hd["heading_offset_deg"])
    return frames, heading, head_xy, world_zero


def align_camera_rows(frame_ids, camera_time):
    """Align complete low-exposure midpoints to a regular Motive take."""
    extra = len(frame_ids) - len(camera_time)
    if extra not in (0, 1, 2):
        raise ValueError(f"Unmatched Motive/camera rows ({extra:+d}); use a verified row clock.")
    first = int(extra == 2)
    return slice(first, first + len(camera_time))


def _onset_neighbors(onset, frame_time, frame_ids):
    frame_time, onset = np.asarray(frame_time), np.asarray(onset)
    if not np.all(np.diff(frame_time) > 0) or len(frame_time) != len(frame_ids):
        raise ValueError("Expected one monotonically increasing ADC time per tracked row.")
    right = np.searchsorted(frame_time, onset, side="right").clip(1, len(frame_time) - 1)
    left = right - 1
    dt = frame_time[right] - frame_time[left]
    f = (onset - frame_time[left]) / dt
    valid = (f >= 0) & (f <= 1) & (dt < .025) & (frame_ids[right] - frame_ids[left] == 1)
    return left, right, f, valid


def _head_xy_vs(head_xy, screen_center_xy, radius, neighbors, trial_valid):
    left, right, f, valid = neighbors
    head = head_xy[left] + f[:, None] * (head_xy[right] - head_xy[left])
    head -= screen_center_xy
    # VS +X is Motive +X. Clockwise VS +90° is Motive −Y.
    head[:, 1] *= -1
    inside = np.linalg.norm(head, axis=1) < radius
    head[~(valid & trial_valid & inside)] = np.nan
    return head


def _clockwise_eye_pose(hd_cw, head_xy, calibration, world_zero, neighbors):
    if len(hd_cw) != len(head_xy):
        raise ValueError("Expected one heading and head position per tracked row.")
    left, right, f, valid_timing = neighbors
    screen_zero = float(calibration["screen_center"])
    angle = np.deg2rad(world_zero - hd_cw - screen_zero)
    ox, oy = calibration["hp_to_eye_center"][:2]
    eye = head_xy + np.column_stack((ox*np.cos(angle) - oy*np.sin(angle),
                                     ox*np.sin(angle) + oy*np.cos(angle)))
    eye -= np.asarray(calibration["screen_bottom_center"][:2])
    turn = (hd_cw[right] - hd_cw[left] + 180) % 360 - 180
    heading = (hd_cw[left] + f * turn) % 360
    xy = eye[left] + f[:, None] * (eye[right] - eye[left])
    valid = (valid_timing & np.isfinite(heading) &
             (np.linalg.norm(xy, axis=1) < calibration["screen_diamter"]/2))
    heading[~valid], xy[~valid] = np.nan, np.nan
    return heading, xy, valid


def clockwise_trial_pose(onset, frame_time, frame_ids, hd_cw, head_xy, calibration, world_zero):
    """Rotate the planar eye offset per exposure, then interpolate to the ADC onset."""
    if len(frame_time) != len(hd_cw):
        raise ValueError("Expected one monotonically increasing ADC time per tracked row.")
    neighbors = _onset_neighbors(onset, frame_time, frame_ids)
    return _clockwise_eye_pose(hd_cw, head_xy, calibration, world_zero, neighbors)


def clockwise_stimulus_arc(stimulus_deg, width_deg, hd_cw, eye_xy, calibration, world_zero):
    """Horizontal arc subtended at the eye. All RF and HD angles increase clockwise."""
    radius = calibration["screen_diamter"] / 2
    def edge(stimulus):
        azimuth = np.deg2rad(calibration["screen_center"] - stimulus)
        bearing = np.rad2deg(np.arctan2(radius*np.sin(azimuth) - eye_xy[..., 1],
                                        radius*np.cos(azimuth) - eye_xy[..., 0]))
        return (world_zero - bearing) - hd_cw
    left = edge(stimulus_deg - width_deg / 2)
    width = (edge(stimulus_deg + width_deg / 2) - left) % 360
    return (left + width / 2 + 180) % 360 - 180, width


def trial_columns(session):
    session = Path(session)
    data = loadmat(session / f"{session.parent.name}.mat", variable_names=["trials"],
                   squeeze_me=True)["trials"].reshape(-1)
    return tuple(data[name].astype(float) for name in
                 ("Square_PositionX", "Square_PositionY", "Square_Size", "Square_Luminance"))


def build_trial_pose(session, edges, frame_time, calibration_path, *, tracking=None,
                     row_slice=None, trial_mask=None):
    session, calibration_path = Path(session), Path(calibration_path)
    x, y, size, lum = trial_columns(session)
    edges = np.asarray(edges, dtype=float).ravel()
    if len(edges) != len(x) + 1 or not np.all(np.diff(edges) > 0):
        raise ValueError("RF pose requires one ordered ADC onset per presentation plus its final end.")
    frames, heading, pos, world_zero = load_tracking(session) if tracking is None else tracking
    rows = align_camera_rows(frames, frame_time) if row_slice is None else row_slice
    calibration = json.loads(calibration_path.read_text())
    neighbors = _onset_neighbors(edges[:-1], frame_time, frames[rows])
    hd, eye, valid = _clockwise_eye_pose(heading[rows], pos[rows], calibration, world_zero, neighbors)
    if trial_mask is not None:
        valid &= trial_mask
    hd[~valid], eye[~valid] = np.nan, np.nan
    head = _head_xy_vs(pos[rows], calibration["screen_bottom_center"][:2],
                       calibration["screen_diamter"]/2, neighbors, valid)
    center, width = clockwise_stimulus_arc(x, size, hd, eye, calibration, world_zero)
    return dict(formatVersion=1, convention="clockwise_hd_rf_v1", sessionId=session.name,
                calibrationPath=str(calibration_path), trialOnset=edges[:-1],
                trialDuration=np.diff(edges), trialValid=valid, hdClockwiseDeg=hd,
                headXYvs=head, eyeXY=eye, worldAzimuthAtHdZeroDeg=world_zero,
                screenZeroWorldDeg=calibration["screen_center"], screenRadius=calibration["screen_diamter"]/2,
                stimulusCenterDeg=x, stimulusHeightDeg=y, stimulusWidthDeg=size, stimulusLuminance=lum,
                egoCenterDeg=center, egoWidthDeg=width)


def save_trial_pose(path, pose):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".mat", delete=False) as tmp:
        try:
            savemat(tmp.name, pose, oned_as="column", do_compression=True)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def add_head_xy_to_pose(session, pose_path, frame_time, output_path, *, row_slice=None):
    """Write a pose with head XY from the supplied ADC camera clock, retaining all original fields."""
    import yaml

    session = Path(session)
    pose = {k: v for k, v in loadmat(pose_path, mat_dtype=True).items() if not k.startswith("__")}
    if pose["sessionId"].item() != session.name:
        raise ValueError("The saved pose must belong to the input recording session.")
    config = yaml.safe_load((session / "data/config/config_used.yaml").read_text())
    frames, pos = _load_head_xy(session, config["input"]["rigid_body"])
    rows = align_camera_rows(frames, frame_time) if row_slice is None else row_slice
    neighbors = _onset_neighbors(pose["trialOnset"].ravel(), frame_time, frames[rows])
    calibration = json.loads(Path(pose["calibrationPath"].item()).read_text())
    pose["headXYvs"] = _head_xy_vs(pos[rows], calibration["screen_bottom_center"][:2],
                                   pose["screenRadius"].item(), neighbors, pose["trialValid"].ravel())
    save_trial_pose(output_path, pose)
