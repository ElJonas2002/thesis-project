"""Synthetic stations with known answers, for tests and accuracy predictions.

Corners are projected exactly, then pixel noise is added; robot poses get small noise. The
board pose of each station is then estimated from the noisy corners by PnP, as on real data.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry as g
from .board import Observation, board_pose
from .solve import EYE_IN_HAND, EYE_TO_HAND

# Plausible lab geometry (metres, base frame). The real values are what we calibrate.
HEAD_EYE = (1.25, 0.05, 0.75)
HEAD_TARGET = (0.45, 0.0, 0.25)
WRIST_T_FLANGE_CAM = g.make_transform(
    Rotation.from_euler('xyz', (2.0, -1.0, 90.0), degrees=True).as_matrix(), (0.065, 0.0, 0.035))
TABLE_T_BASE_BOARD_XY = (0.5, -0.1)

# D435 colour, 1920x1080 (head camera factory values, rounded).
K_D435 = np.array([[1381.5, 0.0, 967.4], [0.0, 1382.2, 535.7], [0.0, 0.0, 1.0]])
SIZE_D435 = (1920, 1080)


@dataclass
class Dataset:
    setup: str
    T_base_flange: np.ndarray  # noisy, as the robot would report
    observations: list
    board_poses: np.ndarray  # PnP from the noisy corners
    T_camera_true: np.ndarray  # T_base_cam or T_flange_cam
    T_board_true: np.ndarray  # T_flange_board or T_base_board
    K: np.ndarray
    D: np.ndarray


def _random_rotation_about(z, max_tilt_deg, rng):
    """A rotation whose z axis is within ``max_tilt_deg`` of ``z``, with a random roll."""
    tilt = np.radians(rng.uniform(0.0, max_tilt_deg))
    az = rng.uniform(0.0, 2 * np.pi)
    local = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
    base = g.look_at((0, 0, 0), z)[:3, :3]
    zz = base @ local
    roll = rng.uniform(-np.pi / 2, np.pi / 2)
    R = g.look_at((0, 0, 0), zz)[:3, :3]
    return R @ Rotation.from_euler('z', roll).as_matrix()


def _observe(T_cam_board, spec, K, D, size, pixel_noise, rng):
    obj = spec.board().getChessboardCorners().astype(np.float64)
    pts_cam = g.apply(T_cam_board, obj)
    if np.any(pts_cam[:, 2] <= 0.05):
        return None
    uv = pts_cam[:, :2] / pts_cam[:, 2:3] @ K[:2, :2].T + K[:2, 2]
    inside = (uv[:, 0] > 5) & (uv[:, 0] < size[0] - 5) & (uv[:, 1] > 5) & (uv[:, 1] < size[1] - 5)
    if inside.sum() < 0.7 * len(obj):
        return None
    ids = np.flatnonzero(inside)
    uv = uv[ids] + rng.normal(0.0, pixel_noise, (len(ids), 2))
    return Observation(ids, uv, obj[ids])


def make_dataset(setup, spec, n_stations=25, pixel_noise=0.3, robot_t_noise=1e-4,
                 robot_r_noise_deg=0.01, max_tilt_deg=40.0, seed=0, K=K_D435, size=SIZE_D435,
                 max_tries=20000):
    """Stations where the whole board-pose pipeline (PnP rules included) accepts the view."""
    rng = np.random.default_rng(seed)
    D = np.zeros(5)
    if setup == EYE_TO_HAND:
        T_base_cam = g.look_at(HEAD_EYE, HEAD_TARGET)
        # Board printed side faces along flange +z; board z points into the board.
        R_fb = np.diag([1.0, -1.0, -1.0])
        T_flange_board = g.make_transform(R_fb, -R_fb @ spec.centre + (0.0, 0.0, 0.006))
        cam_true, board_true = T_base_cam, T_flange_board
    elif setup == EYE_IN_HAND:
        T_base_board = g.make_transform(np.diag([1.0, -1.0, -1.0]),
                                        (*TABLE_T_BASE_BOARD_XY, 0.0))
        cam_true, board_true = WRIST_T_FLANGE_CAM, T_base_board
    else:
        raise ValueError(setup)

    flanges, observations, poses = [], [], []
    for _ in range(max_tries):
        if len(flanges) == n_stations:
            break
        if setup == EYE_TO_HAND:
            pos = np.array(HEAD_TARGET) + rng.uniform((-0.15, -0.25, 0.0), (0.15, 0.25, 0.3))
            to_cam = np.array(HEAD_EYE) - pos
            R = _random_rotation_about(to_cam / np.linalg.norm(to_cam), max_tilt_deg, rng)
            A = g.make_transform(R, pos)
            B = g.invert(T_base_cam) @ A @ T_flange_board
        else:
            centre = g.apply(T_base_board, spec.centre[None])[0]
            dist = rng.uniform(0.3, 0.6)
            R_view = _random_rotation_about(np.array((0.0, 0.0, -1.0)), max_tilt_deg, rng)
            eye = centre - R_view[:, 2] * dist + rng.uniform(-0.05, 0.05, 3)
            T_base_cam = g.make_transform(R_view, eye)
            A = T_base_cam @ g.invert(WRIST_T_FLANGE_CAM)
            B = g.invert(T_base_cam) @ T_base_board
        obs = _observe(B, spec, K, D, size, pixel_noise, rng)
        if obs is None:
            continue
        pose, _ = board_pose(obs, K, D, max_rms=max(1.0, 4 * pixel_noise))
        if pose is None:
            continue
        noise = g.make_transform(
            Rotation.from_rotvec(np.radians(rng.normal(0.0, robot_r_noise_deg, 3))).as_matrix(),
            rng.normal(0.0, robot_t_noise, 3))
        flanges.append(A @ noise)
        observations.append(obs)
        poses.append(pose.T)
    if len(flanges) < n_stations:
        raise RuntimeError(f'only {len(flanges)} of {n_stations} stations were visible')
    return Dataset(setup, np.array(flanges), observations, np.array(poses), cam_true, board_true,
                   K, D)


def render(spec, T_cam_board, K, size, supersample=4, background=90):
    """Grey image of the board seen from ``T_cam_board`` (pinhole, no distortion).

    Supersampling matters: without it, aliasing biases the corners (October finding: ~8 mm).
    """
    import cv2 as cv

    from .board import board_image
    margin_m = 0.005
    image, pitch = board_image(spec, margin_m)
    margin_px = round(margin_m / pitch)
    # Board-image pixel centres -> metric board coordinates (origin at the first square corner).
    pixel_to_board = np.array([[pitch, 0.0, (0.5 - margin_px) * pitch],
                               [0.0, pitch, (0.5 - margin_px) * pitch],
                               [0.0, 0.0, 1.0]])
    n = supersample
    upscale = np.array([[n, 0.0, (n - 1) / 2.0], [0.0, n, (n - 1) / 2.0], [0.0, 0.0, 1.0]])
    R, t = T_cam_board[:3, :3], T_cam_board[:3, 3]
    H = upscale @ K @ np.column_stack((R[:, 0], R[:, 1], t)) @ pixel_to_board
    big = cv.warpPerspective(image, H, (size[0] * n, size[1] * n), flags=cv.INTER_LINEAR,
                             borderMode=cv.BORDER_CONSTANT, borderValue=background)
    return cv.resize(big, size, interpolation=cv.INTER_AREA)
