"""Hand-eye solvers for both setups, written as one problem.

Each station i gives the flange pose ``A_i = T_base_flange`` (from the joint angles) and the
board pose ``B_i = T_cam_board`` (from the image). Both setups have the form

    B_i = P · M_i · Q        (P and Q are the unknowns)

- eye-to-hand (head camera, board on the flange):
  ``M_i = A_i``,  ``P = T_cam_base``,  ``Q = T_flange_board``.
- eye-in-hand (wrist camera, board on the table):
  ``M_i = inv(A_i)``,  ``P = T_cam_flange``,  ``Q = T_base_board``.

The closed-form OpenCV methods give starting values. A joint least-squares fit of the corner
reprojection error over all stations gives the result.
"""
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from . import geometry as g

EYE_TO_HAND = 'eye_to_hand'
EYE_IN_HAND = 'eye_in_hand'
SETUPS = (EYE_TO_HAND, EYE_IN_HAND)

HAND_EYE_METHODS = {
    'tsai': cv.CALIB_HAND_EYE_TSAI,
    'park': cv.CALIB_HAND_EYE_PARK,
    'horaud': cv.CALIB_HAND_EYE_HORAUD,
    'andreff': cv.CALIB_HAND_EYE_ANDREFF,
    'daniilidis': cv.CALIB_HAND_EYE_DANIILIDIS,
}
ROBOT_WORLD_METHODS = {
    'shah': cv.CALIB_ROBOT_WORLD_HAND_EYE_SHAH,
    'li': cv.CALIB_ROBOT_WORLD_HAND_EYE_LI,
}

# Names of the unknowns as the user wants them.
OUTPUT_NAMES = {
    EYE_TO_HAND: ('T_base_cam', 'T_flange_board'),
    EYE_IN_HAND: ('T_flange_cam', 'T_base_board'),
}


def _check_setup(setup):
    if setup not in SETUPS:
        raise ValueError(f'setup must be one of {SETUPS}, got {setup!r}')


def robot_terms(setup, T_base_flange):
    """``M_i`` for each station."""
    _check_setup(setup)
    A = np.asarray(T_base_flange, dtype=np.float64)
    return A if setup == EYE_TO_HAND else np.array([g.invert(a) for a in A])


def outputs(setup, P, Q):
    """``(camera transform, board transform)`` named as in ``OUTPUT_NAMES``."""
    _check_setup(setup)
    return g.invert(P), Q


def _split(Ts):
    Ts = np.asarray(Ts)
    return [T[:3, :3] for T in Ts], [T[:3, 3].reshape(3, 1) for T in Ts]


def closed_form(M, B):
    """
    Starting values ``{method: (P, Q)}`` from every OpenCV method.

    Hand-eye form: inv(M_i) · inv(P) · B_i = Q is OpenCV's ``gripper2base · cam2gripper ·
    target2cam = const``, so ``cam2gripper = inv(P)``. Robot-world form: B_i = P · M_i · Q is
    ``world2cam = gripper2cam · base2gripper · world2base``, so P = gripper2cam and
    Q = inv(base2world).
    """
    M, B = np.asarray(M), np.asarray(B)
    if len(M) != len(B) or len(M) < 3:
        raise ValueError('need at least 3 stations with one robot and one board pose each')
    results, skipped = {}, {}
    R_g2b, t_g2b = _split([g.invert(m) for m in M])
    R_t2c, t_t2c = _split(B)
    for name, flag in HAND_EYE_METHODS.items():
        try:
            R, t = cv.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=flag)
        except cv.error as e:  # degenerate or inconsistent data
            skipped[name] = str(e).strip().splitlines()[-1]
            continue
        R = _proper(R)
        if R is None:
            skipped[name] = 'not a rotation'
            continue
        P = g.invert(g.make_transform(R, t))
        Q = g.average([g.invert(m) @ g.invert(P) @ b for m, b in zip(M, B)])
        results[name] = (P, Q)
    R_w2c, t_w2c = _split(B)
    R_b2g, t_b2g = _split(M)
    for name, flag in ROBOT_WORLD_METHODS.items():
        try:
            R_b2w, t_b2w, R_g2c, t_g2c = cv.calibrateRobotWorldHandEye(
                R_w2c, t_w2c, R_b2g, t_b2g, method=flag)
        except cv.error as e:
            skipped[name] = str(e).strip().splitlines()[-1]
            continue
        R_g2c, R_b2w = _proper(R_g2c), _proper(R_b2w)
        if R_g2c is None or R_b2w is None:
            skipped[name] = 'not a rotation'
            continue
        results[name] = (g.make_transform(R_g2c, t_g2c), g.invert(g.make_transform(R_b2w, t_b2w)))
    if not results:
        raise ValueError(f'no closed-form method gave a valid rotation: {skipped}')
    return results


def _proper(R, tol=1e-3):
    """Nearest rotation to ``R``, or None if ``R`` is far from one (bad or degenerate data)."""
    R = np.asarray(R, dtype=np.float64)
    if not np.all(np.isfinite(R)):
        return None
    U, S, Vt = np.linalg.svd(R)
    if np.linalg.det(U @ Vt) < 0 or np.max(np.abs(S - 1.0)) > tol:
        return None
    return U @ Vt


def _project(T_cam_board, obj, K, D):
    rvec, _ = cv.Rodrigues(T_cam_board[:3, :3])
    pts, _ = cv.projectPoints(obj, rvec, T_cam_board[:3, 3], K, D)
    return pts.reshape(-1, 2)


def reprojection_residuals(P, Q, M, observations, K, D):
    """Per-station ``(N_i, 2)`` pixel residuals of the model ``P · M_i · Q``."""
    return [_project(P @ m @ Q, o.object_points, K, D) - o.image_points
            for m, o in zip(M, observations)]


def rms(residuals):
    r = np.concatenate([np.asarray(x).reshape(-1, 2) for x in residuals])
    return float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


@dataclass
class Solution:
    setup: str
    P: np.ndarray
    Q: np.ndarray
    rms_px: float
    station_rms_px: list
    start_method: str
    closed_form: dict = field(repr=False)
    std: dict = field(default_factory=dict)  # 1-sigma of the camera transform: mm and deg

    @property
    def camera(self):
        return outputs(self.setup, self.P, self.Q)[0]

    @property
    def board(self):
        return outputs(self.setup, self.P, self.Q)[1]


def _uncertainty(result, setup, n_samples=300, seed=0):
    """1-sigma of the camera transform, from the Gauss-Newton covariance of the fit."""
    J = result.jac
    dof = max(J.shape[0] - J.shape[1], 1)
    s2 = 2.0 * result.cost / dof
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return {}
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(result.x, cov, size=n_samples)
    T0 = outputs(setup, g.from_vec(result.x[:6]), g.from_vec(result.x[6:]))[0]
    d = np.array([g.difference(outputs(setup, g.from_vec(s[:6]), g.from_vec(s[6:]))[0], T0)
                  for s in samples])
    return {'translation_mm': float(np.sqrt(np.mean(d[:, 0] ** 2)) * 1e3),
            'rotation_deg': float(np.sqrt(np.mean(d[:, 1] ** 2)))}


def solve(setup, T_base_flange, observations, board_poses, K, D, loss='soft_l1', f_scale_px=1.0):
    """
    Calibrate one camera.

    ``T_base_flange``: (N, 4, 4) flange poses. ``observations``: N ``board.Observation``.
    ``board_poses``: N ``T_cam_board`` from PnP (used only for the starting values).
    """
    M = robot_terms(setup, T_base_flange)
    B = np.asarray(board_poses)
    starts = closed_form(M, B)
    # Start from the closed-form solution that already fits the corners best.
    scores = {k: rms(reprojection_residuals(P, Q, M, observations, K, D))
              for k, (P, Q) in starts.items()}
    best = min(scores, key=scores.get)
    x0 = np.concatenate((g.to_vec(starts[best][0]), g.to_vec(starts[best][1])))

    def fun(x):
        P, Q = g.from_vec(x[:6]), g.from_vec(x[6:])
        return np.concatenate([r.ravel() for r in
                               reprojection_residuals(P, Q, M, observations, K, D)])

    result = least_squares(fun, x0, loss=loss, f_scale=f_scale_px, x_scale='jac')
    P, Q = g.from_vec(result.x[:6]), g.from_vec(result.x[6:])
    residuals = reprojection_residuals(P, Q, M, observations, K, D)
    return Solution(setup, P, Q, rms(residuals), [rms([r]) for r in residuals], best, starts,
                    _uncertainty(result, setup))
