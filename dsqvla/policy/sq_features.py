"""
Superquadric records to the fixed-size input of the injector.

Rigid and deformable primitives use the same layout. A rigid checkpoint leaves the deformation
fields at 0, which here means "not deformed", so both thesis variants run the same network.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

MAX_PRIMITIVES = 16  # SuperFlex has 16 queries per object

# Columns of the feature array.
POSITION = slice(0, 3)
ROTATION = slice(3, 9)      # x and y axes of the rotation matrix
SIZE = slice(9, 12)
EXPONENTS = slice(12, 14)
TAPERING = slice(14, 16)
BENDING = slice(16, 22)     # (cos, sin) per bending axis, in x, y, z order
DEFORMATION = slice(14, 22)
N_FEATURES = 22

# SuperFlex exponents lie in (0.1, 1.9).
EXPONENT_CENTRE, EXPONENT_HALF_RANGE = 1.0, 0.9


@dataclass(frozen=True)
class FeatureScaling:
    """Centres and scales that bring positions and log half-axes to about [-1, 1]."""

    position_centre: tuple[float, float, float]  # m, in the frame of the records
    position_scale: float                        # m
    log_size_centre: float                       # log(m)
    log_size_scale: float

    def __post_init__(self):
        if len(self.position_centre) != 3:
            raise ValueError('position_centre needs 3 values')
        if self.position_scale <= 0 or self.log_size_scale <= 0:
            raise ValueError('feature scales must be positive')


def _columns(records, *names):
    return np.stack([records[name] for name in names], axis=-1).astype(np.float64)


def superquadric_features(records, scaling):
    """
    Encode one object's primitives, a SUPERQUADRIC_DTYPE array of up to MAX_PRIMITIVES rows.

    Returns features (MAX_PRIMITIVES, N_FEATURES) float32, zero-padded, and a mask
    (MAX_PRIMITIVES,) that is True for real primitives. No records give an all-False mask.
    """
    count = len(records)
    if count > MAX_PRIMITIVES:
        raise ValueError(f'at most {MAX_PRIMITIVES} primitives per object, got {count}')
    features = np.zeros((MAX_PRIMITIVES, N_FEATURES), np.float32)
    mask = np.arange(MAX_PRIMITIVES) < count
    if count == 0:
        return features, mask

    half_axes = _columns(records, 'sx', 'sy', 'sz')
    matrices = Rotation.from_quat(_columns(records, 'qx', 'qy', 'qz', 'qw')).as_matrix()
    # Curvature times half-axis is the arc's half-angle: no unit, below pi. The bend direction
    # only means something when the primitive bends, so the arc multiplies it.
    arc = _columns(records, 'bend_k_x', 'bend_k_y', 'bend_k_z') * half_axes
    direction = _columns(records, 'bend_a_x', 'bend_a_y', 'bend_a_z')

    rows = features[:count]
    rows[:, POSITION] = ((_columns(records, 'x', 'y', 'z') - scaling.position_centre)
                         / scaling.position_scale)
    rows[:, ROTATION] = np.concatenate([matrices[:, :, 0], matrices[:, :, 1]], axis=-1)
    rows[:, SIZE] = (np.log(half_axes) - scaling.log_size_centre) / scaling.log_size_scale
    rows[:, EXPONENTS] = ((_columns(records, 'eps_prof', 'eps_sect') - EXPONENT_CENTRE)
                          / EXPONENT_HALF_RANGE)
    rows[:, TAPERING] = _columns(records, 'taper_x', 'taper_y')
    rows[:, BENDING] = np.stack([arc * np.cos(direction), arc * np.sin(direction)],
                                axis=-1).reshape(count, -1)
    if not np.isfinite(rows).all():
        raise ValueError('superquadric records give non-finite features')
    return features, mask
