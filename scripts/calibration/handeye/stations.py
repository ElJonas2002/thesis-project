"""Recommended calibration stations (plan PLAN-DSQ-06, W9.2-W9.4).

Stations are drawn from a low-discrepancy set of camera-relative targets (distance, place in
the image, tilt, roll). Kept: those the arm can reach (nominal IK, joint margins, above the
table) and the board pipeline accepts on a rendered image. Then a spread-out subset is chosen
(farthest-point sampling) and put in an order that keeps joint motion short.

The head-camera pose and the wrist-camera mount are assumed (``synthetic``): they are what we
calibrate. So each station is described relative to the camera, which the operator can match
on the live view whatever the real poses are.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from . import franka, geometry as g, synthetic
from .board import board_pose, detect
from .solve import EYE_IN_HAND, EYE_TO_HAND

JOINT_MARGIN = 0.15  # rad from each limit
MIN_HEIGHT = 0.05  # m above the table for every joint and board corner
READY = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])  # Franka 'ready' posture


@dataclass
class Station:
    index: int
    role: str  # 'fit', 'holdout' or 'repeat'
    q: np.ndarray
    T_base_flange: np.ndarray
    T_cam_board: np.ndarray
    target: dict = field(default_factory=dict)  # camera-relative description


def _board_rotation(view_dir, tilt_deg, azimuth_deg, roll_deg):
    """Board axes in the camera frame: z (into the board) tilted from the viewing ray."""
    z0 = view_dir / np.linalg.norm(view_dir)
    base = g.look_at((0, 0, 0), z0, up=(0.0, -1.0, 0.0))[:3, :3]  # x right, y down in view
    tilt = Rotation.from_rotvec(np.radians(tilt_deg) * np.array(
        [np.cos(np.radians(azimuth_deg)), np.sin(np.radians(azimuth_deg)), 0.0]))
    roll = Rotation.from_euler('z', roll_deg, degrees=True)
    return base @ (tilt * roll).as_matrix()


def _ray(u, v, K):
    return np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])


def _within_margin(q):
    return np.all(q > franka.Q_MIN + JOINT_MARGIN) and np.all(q < franka.Q_MAX - JOINT_MARGIN)


def joint_positions(q):
    """Origins of links 1-7 and the flange in the base frame, for drawings and table checks."""
    T, pts = np.eye(4), [np.zeros(3)]
    for (a, d, alpha), theta in zip(franka.DH, q):
        T = T @ franka._craig(a, d, alpha, theta)
        pts.append(T[:3, 3].copy())
    pts.append((T @ franka.T_LINK7_FLANGE)[:3, 3])
    return np.array(pts)


def _above_table(q, extra_points=()):
    pts = joint_positions(q)[2:]
    ok = np.all(pts[:, 2] > MIN_HEIGHT)
    return ok and all(p[2] > MIN_HEIGHT for p in extra_points)


def _accepted(spec, B, K, size):
    img = synthetic.render(spec, B, K, size)
    obs = detect(img, spec)
    if obs is None or len(obs.ids) < spec.inner_corners:  # the whole board must be visible
        return False
    pose, _ = board_pose(obs, K, np.zeros(5))
    return pose is not None


def head_scene(spec):
    """Assumed head camera (``T_base_cam``) and board on the flange (``T_flange_board``)."""
    R_fb = np.diag([1.0, -1.0, -1.0])
    return (g.look_at(synthetic.HEAD_EYE, synthetic.HEAD_TARGET),
            g.make_transform(R_fb, -R_fb @ spec.centre + (0.0, 0.0, 0.006)))


def table_scene():
    """Assumed wrist mount (``T_flange_cam``) and table board (``T_base_board``)."""
    return (synthetic.WRIST_T_FLANGE_CAM,
            g.make_transform(np.diag([1.0, -1.0, -1.0]), (*synthetic.TABLE_T_BASE_BOARD_XY, 0.0)))


def candidates(setup, spec, n=512, seed=0, K=synthetic.K_D435, size=synthetic.SIZE_D435,
               max_feasible=160):
    """Feasible candidates: ``(q, T_base_flange, T_cam_board, target)``."""
    sampler = qmc.Halton(d=6, seed=seed)
    out = []
    if setup == EYE_TO_HAND:
        T_base_cam, T_flange_board = head_scene(spec)
        lo, hi = (0.65, 0.3, 0.3, 20.0, 0.0, -60.0), (1.15, 0.7, 0.7, 45.0, 360.0, 60.0)
    else:
        T_flange_cam, T_base_board = table_scene()
        lo, hi = (0.30, -0.03, -0.03, 20.0, 0.0, -60.0), (0.55, 0.03, 0.03, 45.0, 360.0, 60.0)
    for x in qmc.scale(sampler.random(n), lo, hi):
        dist, a, b, tilt, az, roll = x
        if setup == EYE_TO_HAND:
            u, v = a * size[0], b * size[1]
            R = _board_rotation(_ray(u, v, K), tilt, az, roll)
            centre = _ray(u, v, K) / np.linalg.norm(_ray(u, v, K)) * dist
            B = g.make_transform(R, centre - R @ spec.centre)
            A = T_base_cam @ B @ g.invert(T_flange_board)
            extra = g.apply(A @ T_flange_board, spec.board().getChessboardCorners())
            target = {'distance_m': dist, 'image_u': a, 'image_v': b, 'tilt_deg': tilt,
                      'tilt_azimuth_deg': az, 'roll_deg': roll}
        else:
            centre = g.apply(T_base_board, spec.centre[None])[0] + np.array((a, b, 0.0))
            # Camera above the board: its ray tilted from the vertical by ``tilt``.
            d = Rotation.from_rotvec(np.radians(tilt) * np.array(
                [np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])).apply((0.0, 0.0, -1.0))
            eye = centre - d * dist
            T_base_cam = g.look_at(eye, centre, up=(1.0, 0.0, 0.0))
            T_base_cam = T_base_cam @ g.make_transform(
                Rotation.from_euler('z', roll, degrees=True).as_matrix(), np.zeros(3))
            A = T_base_cam @ g.invert(T_flange_cam)
            B = g.invert(T_base_cam) @ T_base_board
            extra = [eye]
            target = {'distance_m': dist, 'tilt_deg': tilt, 'tilt_azimuth_deg': az,
                      'roll_deg': roll, 'aim_offset_m': (a, b)}
        if not _accepted(spec, B, K, size):  # cheap test first
            continue
        q = _ik(A, [c[0] for c in out[-6:]], extra)
        if q is None:
            continue
        out.append((q, A, B, target))
        if len(out) >= max_feasible:
            break
    return out


def _ik(A, seeds, extra, restarts=6):
    """IK near the 'ready' posture first, then from recent solutions, then random starts."""
    for q0 in [READY] + list(seeds)[::-1] + [None]:
        q = franka.ik(A, q0=q0, restarts=0 if q0 is not None else restarts, seed=len(seeds),
                      prefer=READY)
        if q is not None and _within_margin(q) and _above_table(q, extra):
            return q
    return None


def _pose_distance(A1, A2):
    """Rotation angle / 30 deg + translation / 0.15 m: one unit is a 'clearly different' pose."""
    dt, dr = g.difference(A1, A2)
    return dr / 30.0 + dt / 0.15


def select(cands, n):
    """Farthest-point subset of ``n`` candidates, starting from the one nearest their centre."""
    if len(cands) < n:
        raise RuntimeError(f'only {len(cands)} feasible candidates for {n} stations')
    A = [c[1] for c in cands]
    mean_t = np.mean([a[:3, 3] for a in A], axis=0)
    chosen = [int(np.argmin([np.linalg.norm(a[:3, 3] - mean_t) for a in A]))]
    dist = np.array([_pose_distance(A[chosen[0]], a) for a in A])
    while len(chosen) < n:
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, [_pose_distance(A[k], a) for a in A])
    return [cands[k] for k in chosen]


def order(selected, start=READY):
    """Nearest-neighbour tour in joint space from the 'ready' pose."""
    left, tour, q = list(range(len(selected))), [], start
    while left:
        k = min(left, key=lambda i: np.linalg.norm(selected[i][0] - q))
        tour.append(selected[k])
        q = selected[k][0]
        left.remove(k)
    return tour


def smooth(tour, setup, spec):
    """Re-solve each station's IK from the previous one; keep it if the arm moves less."""
    out = [tour[0]]
    for q, A, B, t in tour[1:]:
        prev = out[-1][0]
        extra = [A[:3, 3]]
        q2 = franka.ik(A, q0=prev, prefer=READY)
        if (q2 is not None and _within_margin(q2) and _above_table(q2, extra)
                and np.abs(q2 - prev).max() < np.abs(q - prev).max()):
            q = q2
        out.append((q, A, B, t))
    return out


def plan(setup, spec, n_fit=25, n_holdout=5, seed=0, n_candidates=512, max_feasible=160):
    """Stations in visiting order: every 6th is held out; the first is repeated at the end."""
    n = n_fit + n_holdout
    cands = candidates(setup, spec, n=n_candidates, seed=seed, max_feasible=max_feasible)
    tour = smooth(order(select(cands, n)), setup, spec)
    every = n // n_holdout
    stations = [Station(i + 1, 'holdout' if (i + 1) % every == 0 else 'fit', q, A, B, t)
                for i, (q, A, B, t) in enumerate(tour)]
    first = stations[0]
    stations.append(Station(n + 1, 'repeat', first.q, first.T_base_flange, first.T_cam_board,
                            dict(first.target, repeats=1)))
    return stations


def predict(setup, spec, stations, trials=20, pixel_noise=0.3, robot_t_noise=1e-4,
            robot_r_noise_deg=0.01, seed=0, K=synthetic.K_D435, size=synthetic.SIZE_D435):
    """Monte Carlo error of the camera transform for exactly these fit stations."""
    from .solve import solve
    if setup == EYE_TO_HAND:
        cam_true, board_true = head_scene(spec)
        T_true = cam_true
    else:
        T_true, board_true = table_scene()
    fit = [s for s in stations if s.role == 'fit']
    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(trials):
        A_noisy, obs, poses = [], [], []
        for s in fit:
            o = synthetic._observe(s.T_cam_board, spec, K, np.zeros(5), size, pixel_noise, rng)
            p, _ = board_pose(o, K, np.zeros(5), max_rms=2.0)
            if p is None:
                continue
            noise = g.make_transform(Rotation.from_rotvec(
                np.radians(rng.normal(0.0, robot_r_noise_deg, 3))).as_matrix(),
                rng.normal(0.0, robot_t_noise, 3))
            A_noisy.append(s.T_base_flange @ noise)
            obs.append(o)
            poses.append(p.T)
        sol = solve(setup, np.array(A_noisy), obs, np.array(poses), K, np.zeros(5))
        errors.append(g.difference(sol.camera, T_true))
    e = np.array(errors)
    return {'translation_mm_median': float(np.median(e[:, 0]) * 1e3),
            'translation_mm_p90': float(np.percentile(e[:, 0], 90) * 1e3),
            'rotation_deg_median': float(np.median(e[:, 1])),
            'rotation_deg_p90': float(np.percentile(e[:, 1], 90))}
