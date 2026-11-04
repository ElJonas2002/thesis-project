"""Synthetic checks for the single-view helpers shared by both FastSAM nodes."""
import numpy as np
import pytest

cv = pytest.importorskip('cv2')
pytest.importorskip('sensor_msgs')

from intel_realsense.bgrem_utils import (  # noqa: E402, I100
    camera_rays, clean_labels, cloud_message, fit_table, instance_cloud, paint_labels,
    TableParams)
from std_msgs.msg import Header  # noqa: E402, I100

K = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0]
SHAPE = (480, 640)


def table_with_box():
    """Depth of a fronto-parallel table at 0.8 m with a 10 cm raised square block."""
    depth = np.full(SHAPE, 0.8, np.float32)
    depth[200:280, 280:360] = 0.7
    return depth


def test_camera_rays():
    rays = camera_rays(K, SHAPE[1], SHAPE[0])
    assert rays.shape == (*SHAPE, 2)
    np.testing.assert_allclose(rays[240, 320], [0.0, 0.0])
    np.testing.assert_allclose(rays[0, 0], [-320 / 600, -240 / 600])
    assert camera_rays([0.0] * 9, 640, 480) is None


def test_fit_table_splits_raised_pixels():
    rays = camera_rays(K, SHAPE[1], SHAPE[0])
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    params = TableParams(edge_threshold=0.0)
    in_volume, above, points, plane = fit_table(table_with_box(), rays, params, None,
                                                np.random.default_rng(0), kernel)
    assert in_volume.all()
    assert points.shape == (SHAPE[0] * SHAPE[1], 3)
    np.testing.assert_allclose(plane[0], [0.0, 0.0, -1.0], atol=1e-5)
    assert plane[1] == pytest.approx(0.8, abs=1e-4)   # float32 rays
    assert above[200:280, 280:360].all()
    assert np.count_nonzero(above) == 80 * 80

    # A frozen plane is reused as is.
    frozen = (np.array([0.0, 0.0, -1.0]), 0.75)
    frozen_params = TableParams(edge_threshold=0.0, freeze_plane=True)
    *_, kept = fit_table(table_with_box(), rays, frozen_params, frozen,
                         np.random.default_rng(0), kernel)
    assert kept is frozen


def test_table_params_from_dict_ignores_other_keys():
    params = TableParams.from_dict({'plane_clearance': 0.02, 'conf': 0.7})
    assert params.plane_clearance == 0.02
    assert params.min_depth == TableParams().min_depth


def test_labels_nested_masks_and_slivers():
    masks = np.zeros((2, 10, 10), bool)
    masks[0, :, :] = True          # large mask
    masks[1, 2:5, 2:5] = True      # nested small mask wins its overlap
    silhouettes = paint_labels(masks, (10, 10))
    assert silhouettes[3, 3] == 2 and silhouettes[0, 0] == 1

    above = np.ones((10, 10), bool)
    above[:, 5:] = False
    labels = clean_labels(silhouettes, above, min_blob_area=5)
    assert labels[3, 3] == 2 and labels[0, 0] == 1
    assert not labels[:, 5:].any()
    # Instance 2 has 9 pixels: a sliver once min_blob_area exceeds that.
    assert not (clean_labels(silhouettes, above, min_blob_area=10) == 2).any()


def test_instance_cloud_and_message_layout():
    labels = np.array([[0, 1], [2, 0]], np.int32)
    in_volume = np.array([[True, True], [True, False]])
    points = np.arange(9, dtype=np.float32).reshape(3, 3)
    pts, ids = instance_cloud(labels, in_volume, points)
    np.testing.assert_array_equal(ids, [1.0, 2.0])
    np.testing.assert_array_equal(pts, points[1:])

    msg = cloud_message(Header(frame_id='cam'), pts, ids)
    decoded = np.frombuffer(msg.data, np.float32).reshape(-1, 4)
    assert msg.point_step == 16 and msg.width == 2
    np.testing.assert_array_equal(decoded[:, :3], pts)
    np.testing.assert_array_equal(decoded[:, 3], ids)
