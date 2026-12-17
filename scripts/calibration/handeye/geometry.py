"""Rigid transforms.

A transform ``T_a_b`` is a 4x4 homogeneous matrix that maps points expressed in frame ``b``
into frame ``a``. Quaternions use the order ``(x, y, z, w)``. Adapted from the October
two-camera calibration (src/intel_realsense/intel_realsense/calibration_utils.py).
"""
import numpy as np


def _rotation():
    # Imported on first use, so modules that only need make_transform (the board code in the
    # capture tool) run on the lab PC, which may not have scipy.
    from scipy.spatial.transform import Rotation
    return Rotation


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def invert(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def apply(T, points):
    """Map ``(N, 3)`` points from the child frame of ``T`` into its parent frame."""
    return np.asarray(points, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def to_vec(T):
    """6-vector ``(rotation vector, translation)``."""
    return np.concatenate((_rotation().from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]))


def from_vec(v):
    v = np.asarray(v, dtype=np.float64)
    return make_transform(_rotation().from_rotvec(v[:3]).as_matrix(), v[3:6])


def quaternion(T):
    return _rotation().from_matrix(T[:3, :3]).as_quat()  # (x, y, z, w)


def rotation_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def difference(T_a, T_b):
    """``(translation distance in m, rotation angle in deg)`` between two poses."""
    return (float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3])),
            rotation_angle_deg(T_a[:3, :3].T @ T_b[:3, :3]))


def mean_rotation(rotations):
    """Markley's eigenvector mean of ``(N, 3, 3)`` rotations (immune to the q / -q sign)."""
    Q = _rotation().from_matrix(np.asarray(rotations)).as_quat()
    _, vectors = np.linalg.eigh(Q.T @ Q)
    return _rotation().from_quat(vectors[:, -1]).as_matrix()


def average(transforms):
    """Mean pose of ``(N, 4, 4)`` transforms."""
    Ts = np.asarray(transforms, dtype=np.float64)
    return make_transform(mean_rotation(Ts[:, :3, :3]), Ts[:, :3, 3].mean(axis=0))


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """``T_world_cam`` of an OpenCV optical camera (x right, y down, z forward) at ``eye``."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:  # looking along ``up``: any horizontal x will do
        x = np.cross(z, (1.0, 0.0, 0.0))
    x /= np.linalg.norm(x)
    return make_transform(np.column_stack((x, np.cross(z, x), z)), eye)
