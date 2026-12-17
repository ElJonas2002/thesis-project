"""CPU tests for the superquadric features."""
import numpy as np
import pytest

from dsqvla.decomposition.sq_records import SUPERQUADRIC_DTYPE
from dsqvla.policy.sq_features import (BENDING, DEFORMATION, EXPONENTS, FeatureScaling,
                                       MAX_PRIMITIVES, N_FEATURES, POSITION, ROTATION, SIZE,
                                       superquadric_features, TAPERING)

SCALING = FeatureScaling(position_centre=(0.0, 0.0, 0.75), position_scale=0.5,
                         log_size_centre=float(np.log(0.02)), log_size_scale=0.7)


def make_records(count=1, **fields):
    """Upright, rigid, unremarkable primitives, with `fields` overriding any column."""
    records = np.zeros(count, SUPERQUADRIC_DTYPE)
    defaults = dict(z=0.75, qw=1.0, sx=0.02, sy=0.03, sz=0.04, eps_prof=1.0, eps_sect=1.0)
    for name, value in {**defaults, **fields}.items():
        records[name] = value
    return records


def first_row(**fields):
    return superquadric_features(make_records(**fields), SCALING)[0][0]


def test_columns_cover_the_layout_once():
    used = [i for part in (POSITION, ROTATION, SIZE, EXPONENTS, TAPERING, BENDING)
            for i in range(N_FEATURES)[part]]

    assert used == list(range(N_FEATURES))


def test_known_values():
    # 90 deg about z: the x axis becomes y, and the y axis becomes -x.
    row = first_row(x=0.5, qz=np.sqrt(0.5), qw=np.sqrt(0.5), eps_prof=1.9, taper_y=-0.3,
                    bend_k_z=10.0, bend_a_z=np.pi / 2)

    np.testing.assert_allclose(row[POSITION], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(row[ROTATION], [0, 1, 0, -1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(row[SIZE], np.log([1, 1.5, 2]) / 0.7, atol=1e-6)
    np.testing.assert_allclose(row[EXPONENTS], [1, 0], atol=1e-6)
    np.testing.assert_allclose(row[TAPERING], [0, -0.3], atol=1e-6)
    np.testing.assert_allclose(row[BENDING], [0, 0, 0, 0, 0, 10.0 * 0.04], atol=1e-6)


@pytest.mark.parametrize('axis, half_axis, column', [('x', 0.02, 0), ('y', 0.03, 2),
                                                     ('z', 0.04, 4)])
def test_each_bend_uses_the_half_axis_it_acts_along(axis, half_axis, column):
    bending = first_row(**{f'bend_k_{axis}': 5.0})[BENDING]

    expected = np.zeros(6)
    expected[column] = 5.0 * half_axis
    np.testing.assert_allclose(bending, expected, atol=1e-6)


def test_opposite_quaternions_are_the_same_rotation():
    quaternion = np.array([0.1, -0.5, 0.3, 0.8]) / np.linalg.norm([0.1, -0.5, 0.3, 0.8])
    rows = [first_row(**dict(zip(('qx', 'qy', 'qz', 'qw'), sign * quaternion)))
            for sign in (1, -1)]

    np.testing.assert_allclose(*rows, atol=1e-6)


def test_bend_angle_has_no_effect_without_curvature():
    np.testing.assert_array_equal(first_row(bend_a_x=2.0, bend_a_z=-1.0), first_row())


def test_bend_angle_is_continuous_at_pi():
    rows = [first_row(bend_k_y=8.0, bend_a_y=angle) for angle in (np.pi - 1e-4, -np.pi + 1e-4)]

    np.testing.assert_allclose(*rows, atol=1e-4)


def test_rigid_records_have_zero_deformation():
    assert not first_row()[DEFORMATION].any()


def test_bending_does_not_depend_on_object_size():
    small = first_row(bend_k_x=12.0)
    large = first_row(sx=0.04, sy=0.06, sz=0.08, bend_k_x=6.0)  # same shape, twice the size

    np.testing.assert_allclose(small[BENDING], large[BENDING], atol=1e-6)


@pytest.mark.parametrize('count', [0, 3, MAX_PRIMITIVES])
def test_mask_marks_the_real_primitives(count):
    features, mask = superquadric_features(make_records(count), SCALING)

    assert features.shape == (MAX_PRIMITIVES, N_FEATURES) and features.dtype == np.float32
    assert mask.tolist() == [True] * count + [False] * (MAX_PRIMITIVES - count)
    assert not features[count:].any()


def test_rejects_too_many_primitives():
    with pytest.raises(ValueError, match='at most 16'):
        superquadric_features(make_records(MAX_PRIMITIVES + 1), SCALING)


def test_rejects_a_flat_primitive():
    with np.errstate(divide='ignore'), pytest.raises(ValueError, match='non-finite'):
        superquadric_features(make_records(sx=0.0), SCALING)


def test_rejects_non_positive_scales():
    with pytest.raises(ValueError, match='positive'):
        FeatureScaling((0, 0, 0), 0.0, 0.0, 1.0)
