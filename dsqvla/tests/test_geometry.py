import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from dsqvla.decomposition import deformable_sq as dsq
from dsqvla.decomposition.bgrem_utils import fit_plane_ransac, paint_labels
from dsqvla.decomposition.superflex_utils import (
    N_POINTS, SuperFlexRunner, canonical_rotation, input_to_camera, surface_quality_metrics,
)

RNG = np.random.default_rng(7)


def primitive(**deformation):
    params = {'scale': torch.tensor([[0.03, 0.02, 0.05]], dtype=torch.float64),
              'shape': torch.tensor([[0.6, 0.9]], dtype=torch.float64),
              'rotate': torch.eye(3, dtype=torch.float64)[None],
              'trans': torch.tensor([[0.1, -0.05, 0.6]], dtype=torch.float64)}
    params.update({k: torch.tensor([v], dtype=torch.float64) for k, v in deformation.items()})
    return params


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_unbend_inverts_bend_within_the_bending_radius(axis):
    points = torch.from_numpy(RNG.uniform(-0.05, 0.05, (200, 3)))
    curvature, angle = torch.tensor(4.0, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
    restored = dsq.unbend(dsq.bend(points, curvature, angle, axis), curvature, angle, axis)
    torch.testing.assert_close(restored, points)


def test_zero_deformation_scores_like_the_rigid_primitive():
    points = torch.from_numpy(RNG.uniform(0.0, 0.7, (100, 3)))
    rigid = dsq.log_inside_outside(points, primitive())
    flat = dsq.log_inside_outside(points, primitive(tapering=[0.0, 0.0], bending_k=[0.0] * 3,
                                                    bending_a=[0.3] * 3))
    torch.testing.assert_close(flat, rigid)


def test_deformed_surface_samples_lie_on_the_implicit_surface():
    params = primitive(tapering=[0.3, -0.2], bending_k=[2.0, 1.0, 0.5], bending_a=[0.4, 1.1, -0.6])
    surface = dsq.surface_grid(params, resolution=8).reshape(-1, 3)
    distance = dsq.radial_distance(surface, params)
    assert distance.abs().max() < 1e-6


class FakeNetwork:
    """One primitive at the centre of the normalised cloud, axis-aligned in the canonical frame."""

    def __call__(self, x):
        batch = x.shape[0]
        return {'exist': torch.ones(batch, 1, 1), 'trans': torch.zeros(batch, 1, 3),
                'scale': torch.full((batch, 1, 3), 0.5), 'shape': torch.ones(batch, 1, 2),
                'rotate': torch.eye(3).expand(batch, 1, 3, 3),
                'bending_k': torch.ones(batch, 1, 3), 'bending_a': torch.zeros(batch, 1, 3),
                'tapering': torch.zeros(batch, 1, 2)}


def test_runner_returns_primitives_in_the_camera_frame_with_metric_units():
    cloud = RNG.normal([0.1, 0.2, 0.8], 0.02, (4096, 3))
    normal = np.array([0.1, -0.9, -0.3]) / np.linalg.norm([0.1, -0.9, -0.3])
    runner = SuperFlexRunner(None, device='cpu', denoise=False, complete=False,
                             canonical=True, uniform=False, model=FakeNetwork())
    result, = runner([cloud], (normal, 0.5))
    canonical = cloud @ canonical_rotation(normal).T
    size = 2.0 * np.abs(canonical - canonical.mean(0)).max()
    np.testing.assert_allclose(result['trans'][0], cloud.mean(0), atol=1e-6)
    np.testing.assert_allclose(result['scale'][0], 0.5 * size, rtol=1e-6)
    np.testing.assert_allclose(result['rotate'][0][:, 1], normal, atol=1e-6)  # canonical up = table normal
    np.testing.assert_allclose(result['bending_k'][0], 1.0 / size, rtol=1e-5)


class RecordingNetwork(FakeNetwork):
    def __call__(self, x):
        self.seen = x.clone()
        return super().__call__(x)


def test_runner_keeps_the_exact_network_input_and_maps_it_back_to_the_camera():
    clouds = [RNG.normal([0.1, 0.2, 0.8], 0.02, (3000, 3)), RNG.normal([-0.2, 0.1, 0.7], 0.03, (5000, 3))]
    normal = np.array([0.1, -0.9, -0.3]) / np.linalg.norm([0.1, -0.9, -0.3])
    network = RecordingNetwork()
    runner = SuperFlexRunner(None, device='cpu', denoise=False, complete=False,
                             canonical=True, uniform=False, model=network)
    runner(clouds, (normal, 0.5))
    assert len(runner.last_inputs) == 2
    for b, (cloud, saved) in enumerate(zip(clouds, runner.last_inputs)):
        assert saved['points'].shape == (N_POINTS, 3) and saved['points'].dtype == np.float32
        np.testing.assert_array_equal(saved['points'], network.seen[b].numpy())
        # Without completion every input point is a (resampled) point of the raw cloud.
        distance, _ = cKDTree(cloud).query(input_to_camera(saved))
        assert distance.max() < 1e-6


def test_identical_surfaces_score_perfectly():
    surface = RNG.uniform(-0.05, 0.05, (500, 3))
    metrics = surface_quality_metrics(surface, surface, normalization_scale=0.1)
    assert metrics['chamfer_l1_mm'] == 0.0 and metrics['f_score_1pct'] == 1.0


def test_ransac_finds_the_table_with_its_normal_towards_the_camera():
    xy = RNG.uniform(-0.4, 0.4, (2000, 2))
    table = np.column_stack((xy, 0.9 + 0.2 * xy[:, 1]))
    clutter = RNG.uniform([-0.2, -0.2, 0.5], [0.2, 0.2, 0.8], (300, 3))
    normal, offset = fit_plane_ransac(np.vstack((table, clutter)), 0.005, 128, RNG)
    expected = np.array([0.0, 0.2, -1.0]) / np.linalg.norm([0.0, 0.2, -1.0])
    np.testing.assert_allclose(normal, expected, atol=1e-6)
    assert offset > 0 and np.allclose(table @ normal + offset, 0.0, atol=1e-6)


def test_nested_smaller_mask_wins_the_overlap():
    outer = np.zeros((6, 6), bool)
    outer[1:5, 1:5] = True
    inner = np.zeros((6, 6), bool)
    inner[2:4, 2:4] = True
    labels = paint_labels(np.array([inner, outer]), (6, 6))
    assert labels[2, 2] == 1 and labels[1, 1] == 2 and labels[0, 0] == 0
