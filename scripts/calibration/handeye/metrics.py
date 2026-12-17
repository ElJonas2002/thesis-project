"""Quality checks of a calibration (plan PLAN-DSQ-06, section 5)."""
import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry as g
from .solve import outputs, reprojection_residuals, rms, robot_terms


def rotation_span_deg(T_base_flange):
    """
    Spread of the station orientations along their 3 principal axes (deg, largest first).

    The rotations are taken relative to their mean; the span along an axis is max - min of
    the rotation-vector components along it. The plan asks for >= 30 deg on at least 2 axes.
    """
    R = np.asarray(T_base_flange)[:, :3, :3]
    R_mean = g.mean_rotation(R)
    v = np.degrees(Rotation.from_matrix(np.einsum('ji,njk->nik', R_mean, R)).as_rotvec())
    v = v - v.mean(axis=0)
    _, _, axes = np.linalg.svd(v, full_matrices=False)
    proj = v @ axes.T
    return sorted((proj.max(axis=0) - proj.min(axis=0)).tolist(), reverse=True)


def held_out(solution, T_base_flange, observations, board_poses, K, D):
    """
    Errors on stations not used in the fit.

    Returns reprojection RMS (px) and the distance (m) between each board corner placed by
    the calibration and the same corner placed by that image's own PnP pose.
    """
    M = robot_terms(solution.setup, T_base_flange)
    res = reprojection_residuals(solution.P, solution.Q, M, observations, K, D)
    dist = []
    for m, o, B in zip(M, observations, board_poses):
        predicted = g.apply(solution.P @ m @ solution.Q, o.object_points)
        dist.append(np.linalg.norm(predicted - g.apply(B, o.object_points), axis=1))
    dist = np.concatenate(dist)
    return {'rms_px': rms(res),
            'corner_error_median_mm': float(np.median(dist) * 1e3),
            'corner_error_p95_mm': float(np.percentile(dist, 95) * 1e3),
            'stations': len(M)}


def solver_spread(solution):
    """Largest pairwise difference of the camera transform between closed-form methods."""
    cams = {k: outputs(solution.setup, P, Q)[0] for k, (P, Q) in solution.closed_form.items()}
    names = list(cams)
    worst_t, worst_r, pair_t, pair_r = 0.0, 0.0, None, None
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            dt, dr = g.difference(cams[a], cams[b])
            if dt > worst_t:
                worst_t, pair_t = dt, (a, b)
            if dr > worst_r:
                worst_r, pair_r = dr, (a, b)
    return {'translation_mm': worst_t * 1e3, 'rotation_deg': worst_r,
            'translation_pair': pair_t, 'rotation_pair': pair_r}


def compare(T_a, T_b):
    """Repeatability or cross-check: difference between two estimates of one transform."""
    dt, dr = g.difference(T_a, T_b)
    return {'translation_mm': dt * 1e3, 'rotation_deg': dr}
