"""Forward kinematics of the Franka Emika Panda (nominal model).

DH table in Craig's (modified) convention, from the Franka documentation
("Robot and interface specifications"). Frames follow libfranka / franka_description:
``panda_link0`` is the base, the flange (``panda_link8``) is 0.107 m along link 7's z axis,
and the TCP (``panda_hand_tcp``) is the flange rotated -45 deg about z, then 0.1034 m along z.

Checked on 2026-12-15: with these values, the TCP pose matches the ``ee_pos`` / ``ee_ori``
the teleop recorder saved, at all 718 steps of the first episode (0.000 mm, 0.000 deg).
The model is nominal: the real arm's absolute error (likely a few mm) is not included.
"""
import numpy as np

from .geometry import make_transform

# (a, d, alpha) per joint, Craig's convention; theta = q_i.
DH = np.array([
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
])
FLANGE_D = 0.107
TCP_Z = 0.1034
TCP_YAW = -np.pi / 4

# Joint limits (rad), Franka documentation; used only to sample synthetic poses.
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def _craig(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def link7(q):
    """``T_base_link7`` for 7 joint angles."""
    q = np.asarray(q, dtype=np.float64).ravel()
    if q.shape != (7,):
        raise ValueError(f'expected 7 joint angles, got shape {q.shape}')
    T = np.eye(4)
    for (a, d, alpha), theta in zip(DH, q):
        T = T @ _craig(a, d, alpha, theta)
    return T


# Flange in link 7: a pure offset along z (also how the Genesis MJCF places the hand).
T_LINK7_FLANGE = make_transform(np.eye(3), (0.0, 0.0, FLANGE_D))
T_FLANGE_TCP = make_transform(
    np.array([[np.cos(TCP_YAW), -np.sin(TCP_YAW), 0.0],
              [np.sin(TCP_YAW), np.cos(TCP_YAW), 0.0],
              [0.0, 0.0, 1.0]]),
    (0.0, 0.0, TCP_Z))


def flange(q):
    """``T_base_flange`` (``panda_link0`` -> ``panda_link8``)."""
    return link7(q) @ T_LINK7_FLANGE


def tcp(q):
    """``T_base_tcp`` (``panda_link0`` -> ``panda_hand_tcp``)."""
    return flange(q) @ T_FLANGE_TCP


def ik(T_base_flange, q0=None, restarts=0, seed=0, max_error=(1e-5, 1e-3), prefer=None):
    """
    Joint angles that put the flange at ``T_base_flange``, or None.

    Numerical: starts from ``q0`` (if given), then from up to ``restarts`` random angles,
    because a single start often stops in a local minimum. With ``prefer`` (7 angles), it
    first solves with a weak pull towards that posture (the arm has one spare degree of
    freedom), then polishes the pose alone.

    For planning and synthetic tests only: it ignores collisions and joint speed, and it is
    never used to command the robot. ``max_error`` = (metres, degrees).
    """
    from scipy.optimize import least_squares
    from .geometry import difference

    target = np.asarray(T_base_flange, dtype=np.float64)

    def residual(q):
        T = flange(q)
        dR = T[:3, :3].T @ target[:3, :3]
        rot = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        return np.concatenate((T[:3, 3] - target[:3, 3], 0.3 * rot))

    rng = np.random.default_rng(seed)
    starts = ([] if q0 is None else [np.asarray(q0, dtype=np.float64)])
    starts += [rng.uniform(Q_MIN, Q_MAX) for _ in range(restarts)]
    for start in starts:
        start = np.clip(start, Q_MIN + 1e-6, Q_MAX - 1e-6)
        if prefer is not None:
            pref = np.asarray(prefer, dtype=np.float64)
            start = least_squares(lambda q: np.concatenate((residual(q), 0.02 * (q - pref))),
                                  start, bounds=(Q_MIN, Q_MAX)).x
        q = least_squares(residual, start, bounds=(Q_MIN, Q_MAX)).x
        dt, dr = difference(flange(q), target)
        if dt <= max_error[0] and dr <= max_error[1]:
            return q
    return None
