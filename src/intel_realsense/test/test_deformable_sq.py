"""Checks for deformable_sq: rigid parity, inverse maps, surface and SuperFlex parity."""
import math
import os
import sys

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cv2')

from intel_realsense import deformable_sq as dsq  # noqa: E402, I100
from intel_realsense.superdec_utils import inside as rigid_inside  # noqa: E402
from intel_realsense.superdec_utils import log_inside_outside as rigid_log_inside_outside  # noqa: E402, E501
from intel_realsense.superdec_utils import point_distances  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SUPERFLEX_ROOT = os.path.join(REPO_ROOT, 'superflex')


def random_rotations(gen, shape):
    q, r = torch.linalg.qr(torch.randn(*shape, 3, 3, generator=gen, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[..., None, :]
    flip = torch.linalg.det(q) < 0
    q[..., 0] = torch.where(flip[..., None], -q[..., 0], q[..., 0])
    return q


def random_params(gen, count, batch=(), deformed=True, eps=(0.2, 1.5), bend=0.5,
                  dtype=torch.float32):
    """
    Random primitives; curvature stays below `bend` / (tapered extent).

    Below 1 / extent no point of the primitive reaches the bending centre, so the bend is
    one-to-one there; SuperFlex's head enforces a bound of that kind.
    """
    shape = (*batch, count)

    def uniform(low, high, *size):
        return low + (high - low) * torch.rand(*shape, *size, generator=gen, dtype=torch.float64)

    params = {'scale': uniform(0.1, 0.5, 3), 'shape': uniform(*eps, 2),
              'rotate': random_rotations(gen, shape), 'trans': uniform(-0.3, 0.3, 3)}
    if deformed:
        params['tapering'] = uniform(-0.6, 0.6, 2)
        ones = torch.ones(*shape, 1, dtype=torch.float64)
        stretch = torch.cat((1.0 + params['tapering'].abs(), ones), -1)
        extent = (params['scale'] * stretch).amax(-1, keepdim=True)
        params['bending_k'] = uniform(0.0, bend, 3) / extent
        params['bending_a'] = uniform(-math.pi, math.pi, 3)
    return {k: v.to(dtype) for k, v in params.items()}


def canonical_box(gen, params, count, fill=1.0):
    """Points spread over the canonical bounding box of every primitive, (..., P, N, 3)."""
    unit = 2.0 * torch.rand(*params['scale'].shape[:-1], count, 3, generator=gen,
                            dtype=params['scale'].dtype) - 1.0
    return fill * unit * params['scale'][..., None, :]


def test_zero_deformation_matches_superdec():
    gen = torch.Generator().manual_seed(0)
    rigid = random_params(gen, 6, deformed=False)
    points = torch.randn(500, 3, generator=gen) * 0.4
    zero = {**rigid, 'tapering': torch.zeros(6, 2), 'bending_k': torch.zeros(6, 3),
            'bending_a': torch.rand(6, 3, generator=gen) * 6.0}

    expected = point_distances(points, rigid)
    for params in (rigid, zero):
        assert torch.equal(dsq.radial_distance(points, params), expected)
        assert torch.equal(dsq.inside(points, params), rigid_inside(points, rigid))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_deform_and_undeform_are_inverse(dtype):
    gen = torch.Generator().manual_seed(1)
    params = random_params(gen, 8, dtype=dtype)
    canonical = canonical_box(gen, params, 400)
    deformed = dsq.deform(canonical, params)
    atol = 1e-5 if dtype == torch.float32 else 1e-12

    assert (deformed - canonical).abs().max() > 1e-2   # the deformation is not trivial
    torch.testing.assert_close(dsq.undeform(deformed, params), canonical, atol=atol, rtol=0)
    torch.testing.assert_close(dsq.deform(dsq.undeform(deformed, params), params), deformed,
                               atol=atol, rtol=0)


def test_single_bend_matches_closed_form():
    """A bend about z maps the x axis onto the circle of radius 1/k through the origin."""
    k = torch.tensor([[2.0]], dtype=torch.float64)
    angle = torch.tensor([[0.0]], dtype=torch.float64)
    w = torch.linspace(-0.4, 0.4, 9, dtype=torch.float64)
    points = torch.stack((torch.zeros_like(w), torch.zeros_like(w), w), -1)[None]
    bent = dsq.bend(points, k, angle, 'z')
    expected = torch.stack(((1 - torch.cos(k * w)) / k, torch.zeros_like(w)[None],
                            torch.sin(k * w) / k), -1)
    torch.testing.assert_close(bent, expected, atol=1e-12, rtol=0)


def test_small_curvature_is_stable():
    """Continuity at k = 0, and float32 keeps the displacement even when k * extent ~ 1e-4."""
    gen = torch.Generator().manual_seed(2)
    params = random_params(gen, 4, dtype=torch.float64)
    canonical = canonical_box(gen, params, 300)
    for curvature in (1e-4, 1e-8):
        tiny = {**params, 'bending_k': params['bending_k'] * curvature}
        exact = dsq.undeform(dsq.deform(canonical, tiny), tiny)
        single = {k: v.float() for k, v in tiny.items()}
        deformed = dsq.deform(canonical.float(), single)
        torch.testing.assert_close(deformed.double(), dsq.deform(canonical, tiny),
                                   atol=2e-7, rtol=0)
        torch.testing.assert_close(dsq.undeform(deformed, single).double(), exact,
                                   atol=2e-7, rtol=0)
    flat = {**params, 'bending_k': torch.zeros_like(params['bending_k'])}
    nearly = {**params, 'bending_k': params['bending_k'] * 1e-12}
    torch.testing.assert_close(dsq.deform(canonical, nearly), dsq.deform(canonical, flat),
                               atol=1e-12, rtol=0)


def test_surface_lies_on_zero_level():
    gen = torch.Generator().manual_seed(3)
    params = random_params(gen, 6, eps=(0.1, 1.9))
    grid = dsq.surface_grid(params, 12)
    points = grid.flatten(1, 2)
    own = torch.stack([dsq.signed_radial_distance(points[p], params)[p] for p in range(6)])
    assert own.abs().max() < 1e-4 * params['scale'].max()


def test_inside_and_sign_agree():
    gen = torch.Generator().manual_seed(4)
    params = random_params(gen, 5)
    canonical = canonical_box(gen, params, 300, fill=1.5)
    points = dsq.to_world(dsq.deform(canonical, params), params)
    # Project the canonical points radially onto the canonical surface (F(l x) = l^(2/e1) F(x)).
    shape = params['shape'][..., None, :]
    log_f = rigid_log_inside_outside(canonical, params['scale'][..., None, :],
                                     shape[..., 0], shape[..., 1])
    on_surface = canonical * torch.exp(-0.5 * shape[..., 0] * log_f)[..., None]
    for p in range(5):
        signed = dsq.signed_radial_distance(points[p], params)[p]
        assert torch.equal(signed < 0, dsq.inside(points[p], params)[p])
        # Shrunk surface points are inside, inflated ones outside, whatever the deformation.
        inner = dsq.to_world(dsq.deform(0.9 * on_surface, params), params)[p]
        outer = dsq.to_world(dsq.deform(1.1 * on_surface, params), params)[p]
        assert dsq.inside(inner, params)[p].all()
        assert not dsq.inside(outer, params)[p].any()
        assert (dsq.signed_radial_distance(inner, params)[p] < 0).all()


def test_scale_equivariance():
    """Metric = c x normalised, provided the curvature is divided by c (denormalisation)."""
    gen = torch.Generator().manual_seed(5)
    params = random_params(gen, 5, dtype=torch.float64)
    points = torch.randn(400, 3, generator=gen, dtype=torch.float64) * 0.4
    c = 0.237
    metric = {**params, 'scale': params['scale'] * c, 'trans': params['trans'] * c,
              'bending_k': params['bending_k'] / c}
    torch.testing.assert_close(dsq.signed_radial_distance(points * c, metric),
                               c * dsq.signed_radial_distance(points, params),
                               atol=1e-12, rtol=1e-9)
    torch.testing.assert_close(dsq.surface_grid(metric, 8), c * dsq.surface_grid(params, 8))


def test_leading_batch_dims():
    gen = torch.Generator().manual_seed(6)
    params = random_params(gen, 4, batch=(3,))
    points = torch.randn(3, 200, 3, generator=gen) * 0.4
    batched = dsq.signed_radial_distance(points, params)
    assert batched.shape == (3, 4, 200)
    for b in range(3):
        single = {k: v[b] for k, v in params.items()}
        torch.testing.assert_close(batched[b], dsq.signed_radial_distance(points[b], single))
    assert dsq.surface_grid(params, 6).shape == (3, 4, 7, 13, 3)


def test_box_poles_and_meridians_stay_on_their_axes():
    """In float32 cos(pi/2) ~ -4e-8, and (-4e-8)^0.1 ~ -0.18 would mirror these vertices."""
    params = {'scale': torch.tensor([[0.4, 0.4, 0.4]]), 'shape': torch.tensor([[0.1, 0.1]]),
              'rotate': torch.eye(3)[None], 'trans': torch.zeros(1, 3)}
    grid = dsq.surface_grid(params, 16)[0]
    for pole, z in ((grid[0], -0.4), (grid[-1], 0.4)):
        torch.testing.assert_close(pole, torch.tensor([0.0, 0.0, z]).expand_as(pole))
    # Columns 8, 16, 24 are omega = -pi/2, 0, pi/2; 0 and 32 are omega = -pi and pi.
    assert (grid[:, [8, 24], 0] == 0).all() and (grid[:, [0, 16, 32], 1] == 0).all()
    assert (grid[:, 16, 0] >= 0).all() and (grid[:, 0, 0] <= 0).all()

    # The area converges with the grid; it stays below the cube's 6 * 0.8^2 = 3.84 because
    # eps = 0.1 still rounds the edges (|x|^20 + |y|^20 = 1).
    coarse, fine = (float(dsq.surface_samples(params, r)[1].sum()) for r in (32, 128))
    assert abs(coarse - fine) < 0.005 * fine and 3.5 < fine < 3.84


def test_sphere_area():
    radius = 0.3
    params = {'scale': torch.full((1, 3), radius), 'shape': torch.ones(1, 2),
              'rotate': torch.eye(3)[None], 'trans': torch.zeros(1, 3)}
    area = float(dsq.surface_samples(params, 32)[1].sum())
    assert abs(area - 4 * math.pi * radius ** 2) < 0.01 * 4 * math.pi * radius ** 2


def test_mesh_is_outward_and_sampling_is_area_uniform():
    radius = 0.3
    params = {'scale': torch.full((1, 3), radius, dtype=torch.float64),
              'shape': torch.ones(1, 2, dtype=torch.float64),
              'rotate': torch.eye(3, dtype=torch.float64)[None],
              'trans': torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float64)}
    vertices, faces = dsq.surface_mesh(params, 24)
    tri = vertices[0, faces]
    normal = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    big = normal.norm(dim=-1) > 1e-12
    outward = (normal * (tri.mean(1) - params['trans'][0])).sum(-1)
    assert (outward[big] > 0).all()

    gen = torch.Generator().manual_seed(7)
    points, owner = dsq.sample_surface(params, 20000, resolution=32, generator=gen)
    assert points.shape == (20000, 3) and (owner == 0).all()
    offset = (points - params['trans'][0]).norm(dim=-1)
    assert (offset - radius).abs().max() < 0.01 * radius
    # Area-uniform on a sphere: z is uniform in [-r, r] (Archimedes), so its mean and
    # variance are 0 and r^2 / 3.
    z = points[:, 2] - params['trans'][0, 2]
    assert abs(float(z.mean())) < 0.01 * radius
    assert abs(float(z.var()) - radius ** 2 / 3) < 0.03 * radius ** 2


def test_sample_surface_splits_by_area():
    params = {'scale': torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]),
              'shape': torch.ones(2, 2), 'rotate': torch.eye(3).repeat(2, 1, 1),
              'trans': torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])}
    _, owner = dsq.sample_surface(params, 20000, generator=torch.Generator().manual_seed(8))
    assert abs(float((owner == 1).float().mean()) - 0.8) < 0.02


@pytest.fixture(scope='module')
def superflex_reference():
    """Load the loss and mesh code of the third-party SuperFlex checkout, if present."""
    if not os.path.isdir(os.path.join(SUPERFLEX_ROOT, 'superflex')):
        pytest.skip('superflex/ checkout not found')
    sys.path.insert(0, SUPERFLEX_ROOT)
    try:
        loss_utils = pytest.importorskip('superflex.loss.utils')
        handler = pytest.importorskip('superflex.utils.predictions_handler')
    finally:
        sys.path.remove(SUPERFLEX_ROOT)
    return loss_utils, handler.PredictionHandler.__new__(handler.PredictionHandler)


def test_unbend_matches_superflex_loss(superflex_reference):
    loss_utils, _ = superflex_reference
    gen = torch.Generator().manual_seed(9)
    params = random_params(gen, 6, dtype=torch.float64)
    local = dsq.deform(canonical_box(gen, params, 300), params)
    for axis, channel in dsq.BENDING_CHANNEL.items():
        k = params['bending_k'][:, channel, None]
        a = params['bending_a'][:, channel, None]
        theirs = loss_utils.inverse_bending_axis(local[..., 0], local[..., 1], local[..., 2],
                                                 k, a, axis)
        # SuperFlex divides by k + 1e-6, hence the tolerance.
        torch.testing.assert_close(dsq.unbend(local, k, a, axis), torch.stack(theirs, -1),
                                   atol=1e-5, rtol=0)


def test_radial_distance_matches_superflex_loss(superflex_reference):
    """Same SDF as SuperFlex's training loss wherever its clamps (safe_pow/safe_mul) are idle."""
    loss_utils, _ = superflex_reference
    gen = torch.Generator().manual_seed(10)
    params = random_params(gen, 5, batch=(1,), eps=(0.5, 1.5), bend=0.3,
                           dtype=torch.float64)
    canonical = canonical_box(gen, params, 2000, fill=1.6)
    points = dsq.to_world(dsq.deform(canonical, params), params).flatten(1, 2)

    ours = dsq.signed_radial_distance(points, params)
    theirs = loss_utils.sdf_batch(points.float(), {k: v.float() for k, v in params.items()})
    canon = dsq.undeform(dsq.to_local(points, params), params) / params['scale'][..., None, :]
    clamp_free = ((canon.abs() > 0.2) & (canon.abs() < 3.0)).all(-1)
    assert clamp_free.float().mean() > 0.3
    torch.testing.assert_close(ours[clamp_free].float(), theirs[clamp_free], atol=5e-4, rtol=1e-3)


def test_surface_matches_superflex_mesh(superflex_reference):
    """Vertices of SuperFlex's own mesh lie on the zero level of our implicit function."""
    _, handler = superflex_reference
    gen = torch.Generator().manual_seed(11)
    params = random_params(gen, 4, eps=(0.3, 1.5), dtype=torch.float64)
    for p in range(4):
        single = {k: v[p].numpy() for k, v in params.items()}
        bending = torch.stack((params['bending_k'][p], params['bending_a'][p]), -1).flatten()
        vertices, _ = handler._superquadric_mesh(
            single['scale'], single['shape'], single['rotate'], single['trans'],
            single['tapering'], bending.numpy(), 20)
        distance = dsq.signed_radial_distance(torch.from_numpy(vertices), params)[p]
        assert distance.abs().max() < 1e-6
