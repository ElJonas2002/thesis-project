"""Checks for superdec_node's outputs: the ~/superquadrics records and the marker meshes."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cv2')
pytest.importorskip('rclpy')
msgs = pytest.importorskip('sensor_msgs.msg')

from intel_realsense import deformable_sq as dsq  # noqa: E402, I100
from intel_realsense.superdec_node import (  # noqa: E402
    local_triangles, quaternion_from_matrix, superquadric_cloud, superquadric_records)
from std_msgs.msg import Header  # noqa: E402

NUMPY_TYPES = {msgs.PointField.FLOAT32: '<f4', msgs.PointField.INT32: '<i4'}


def rotations(rng, count):
    q, r = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[np.linalg.det(q) < 0, :, 0] *= -1
    return q


def result(rng, count, deformed):
    out = {'scale': rng.uniform(0.01, 0.05, (count, 3)),
           'shape': rng.uniform(0.2, 1.5, (count, 2)),
           'rotate': rotations(rng, count), 'trans': rng.uniform(-0.3, 0.3, (count, 3))}
    if deformed:
        out.update({'tapering': rng.uniform(-0.5, 0.5, (count, 2)),
                    'bending_k': rng.uniform(0.0, 8.0, (count, 3)),
                    'bending_a': rng.uniform(-np.pi, np.pi, (count, 3))})
    return out


def matrix_from_quaternion(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def decode(msg):
    """Read the records the way an outside consumer would: from the message's own fields."""
    dtype = np.dtype({'names': [f.name for f in msg.fields],
                      'formats': [NUMPY_TYPES[f.datatype] for f in msg.fields],
                      'offsets': [f.offset for f in msg.fields], 'itemsize': msg.point_step})
    return np.frombuffer(bytes(msg.data), dtype=dtype, count=msg.width)


def test_records_round_trip():
    rng = np.random.default_rng(0)
    results = [result(rng, 3, deformed=True), result(rng, 0, deformed=False),
               result(rng, 2, deformed=False)]
    header = Header(frame_id='camera_color_optical_frame')
    msg = superquadric_cloud(header, superquadric_records([7, 9, 4], results))
    records = decode(msg)

    assert msg.header.frame_id == 'camera_color_optical_frame'
    assert msg.width == 5 and msg.height == 1 and len(msg.data) == msg.row_step
    np.testing.assert_array_equal(records['instance'], [7, 7, 7, 4, 4])
    stacked = {k: np.concatenate([results[0][k], results[2][k]]) for k in results[2]}
    for i, axis in enumerate('xyz'):
        np.testing.assert_allclose(records[axis], stacked['trans'][:, i], rtol=1e-6)
        np.testing.assert_allclose(records['s' + axis], stacked['scale'][:, i], rtol=1e-6)
    np.testing.assert_allclose(records['eps_prof'], stacked['shape'][:, 0], rtol=1e-6)
    np.testing.assert_allclose(records['eps_sect'], stacked['shape'][:, 1], rtol=1e-6)
    for record, rotate in zip(records, stacked['rotate']):
        q = np.array([record['qx'], record['qy'], record['qz'], record['qw']], dtype=np.float64)
        np.testing.assert_allclose(matrix_from_quaternion(q), rotate, atol=1e-6)

    deformed, rigid = records[:3], records[3:]
    np.testing.assert_allclose(deformed['taper_y'], results[0]['tapering'][:, 1], rtol=1e-6)
    for i, axis in enumerate('zxy'):
        np.testing.assert_allclose(deformed['bend_k_' + axis], results[0]['bending_k'][:, i],
                                   rtol=1e-6)
        np.testing.assert_allclose(deformed['bend_a_' + axis], results[0]['bending_a'][:, i],
                                   rtol=1e-6)
    for name in ('taper_x', 'taper_y', 'bend_k_z', 'bend_k_x', 'bend_k_y', 'bend_a_z'):
        assert (rigid[name] == 0).all()


def test_empty_frame():
    msg = superquadric_cloud(Header(), superquadric_records([], []))
    assert msg.width == 0 and len(msg.data) == 0 and len(msg.fields) == 21


@pytest.mark.parametrize('deformed', [False, True])
def test_marker_mesh_lies_on_the_primitive(deformed):
    """Marker vertices, posed like RViz does, lie on the zero level of the primitive."""
    rng = np.random.default_rng(1)
    primitives = result(rng, 3, deformed)
    triangles = local_triangles(primitives, 12)
    assert triangles.shape == (3, 2 * 12 * 24 * 3, 3)
    params = {k: torch.as_tensor(v) for k, v in primitives.items()}
    for i in range(3):
        q = quaternion_from_matrix(primitives['rotate'][i])
        posed = triangles[i] @ matrix_from_quaternion(q).T + primitives['trans'][i]
        distance = dsq.radial_distance(torch.as_tensor(posed), params)[i]
        assert float(distance.max()) < 1e-9
