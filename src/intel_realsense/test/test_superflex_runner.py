"""Checks for the backend runners: SuperFlexRunner outputs, make_runner and stage timings."""
import math
import os

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cv2')

from intel_realsense import deformable_sq as dsq  # noqa: E402, I100
from intel_realsense.superdec_utils import make_runner, SuperDecRunner  # noqa: E402
from intel_realsense.superflex_utils import SuperFlexRunner  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
PLANE = (np.array([0.0, -0.6, -0.8]), 0.5)   # tilted table, like a camera looking down
LIGHT = {'device': 'cpu', 'denoise': False, 'complete': False, 'uniform': False}


class FakeNetwork:
    """Returns fixed normalised primitives (third one switched off) whatever the input."""

    def __init__(self, deformed=True):
        gen = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(3, 3, 3, generator=gen))
        q[torch.linalg.det(q) < 0, :, 0] *= -1
        self.out = {'scale': torch.tensor([[[0.20, 0.10, 0.30], [0.10, 0.15, 0.10],
                                            [0.30, 0.30, 0.30]]]),
                    'shape': torch.tensor([[[0.3, 0.9], [1.0, 0.2], [0.5, 0.5]]]),
                    'rotate': q[None], 'trans': torch.tensor([[[0.1, 0.0, -0.1],
                                                               [-0.2, 0.1, 0.1],
                                                               [0.0, 0.0, 0.0]]]),
                    'exist': torch.tensor([[[0.9], [0.8], [0.1]]]),
                    'assign_matrix': torch.full((1, 4096, 3), 1.0 / 3)}
        if deformed:
            self.out.update({'tapering': torch.tensor([[[0.3, -0.2], [0.0, 0.5], [0.1, 0.1]]]),
                             'bending_k': torch.tensor([[[1.5, 0.0, 0.8], [0.0, 2.0, 0.0],
                                                         [1.0, 1.0, 1.0]]]),
                             'bending_a': torch.tensor([[[0.4, 0.0, -2.0], [0.0, 1.2, 0.0],
                                                         [0.0, 0.0, 0.0]]])})
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return {k: v.expand(x.shape[0], *v.shape[1:]).clone() for k, v in self.out.items()}


def cloud(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(5000, 3)) * [0.04, 0.03, 0.05] + [0.1, 0.2, 0.6]


def test_superflex_results_are_the_normalised_primitives_in_the_camera_frame():
    fake = FakeNetwork()
    runner = SuperFlexRunner(None, None, model=fake, **LIGHT)
    x, shifts, scales, frame = runner.prepare_batch([cloud()], PLANE)
    result = runner.postprocess(fake(x), shifts, scales, frame)[0]

    assert set(result) == {'scale', 'shape', 'rotate', 'trans', 'tapering', 'bending_k',
                           'bending_a'}
    assert all(v.shape[0] == 2 for v in result.values())   # the switched-off one is dropped
    metric = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in result.items()}
    normalised = {k: v[0, :2].double() for k, v in fake.out.items() if k in metric}
    # The same surface, once mapped back by hand from the normalised canonical frame.
    expected = dsq.surface_grid(normalised, 8) * scales[0] + torch.as_tensor(shifts[0])
    expected = expected @ torch.as_tensor(frame)
    torch.testing.assert_close(dsq.surface_grid(metric, 8), expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result['bending_k'],
                               fake.out['bending_k'][0, :2].numpy() / scales[0], rtol=1e-6)


def test_rigid_keys_match_superdec_runner():
    fake = FakeNetwork()
    flex = SuperFlexRunner(None, None, model=fake, **LIGHT)
    dec = SuperDecRunner(None, None, model=fake, merge=False, **LIGHT)
    x, shifts, scales, frame = flex.prepare_batch([cloud(1), cloud(2)], PLANE)
    out = fake(x)
    for a, b in zip(flex.postprocess(out, shifts, scales, frame),
                    dec.postprocess(out, shifts, scales, frame)):
        assert set(b) == {'scale', 'shape', 'rotate', 'trans'}
        for key in b:
            np.testing.assert_array_equal(a[key], b[key])


def test_rigid_superflex_checkpoint_adds_no_keys():
    fake = FakeNetwork(deformed=False)
    runner = SuperFlexRunner(None, None, model=fake, **LIGHT)
    result = runner([cloud()], PLANE)[0]
    assert set(result) == {'scale', 'shape', 'rotate', 'trans'}


def test_superflex_disables_rigid_refinement():
    with pytest.warns(UserWarning, match='merge'):
        runner = SuperFlexRunner(None, None, model=FakeNetwork(), merge=True, **LIGHT)
    assert not runner.merge and not runner.lm
    with pytest.warns(UserWarning, match='lm'):
        SuperFlexRunner(None, None, model=FakeNetwork(), lm=True, **LIGHT)


def test_call_records_stage_timings():
    fake = FakeNetwork()
    runner = SuperFlexRunner(None, None, model=fake, **LIGHT)
    results = runner([cloud(), cloud(3)], PLANE)
    assert len(results) == 2 and fake.calls == 1
    timings = runner.last_timings
    assert list(timings) == ['prepare', 'network', 'postprocess', 'total']
    assert math.isclose(timings['total'], sum(v for k, v in timings.items() if k != 'total'))


def test_make_runner():
    with pytest.raises(ValueError, match='unknown backend'):
        make_runner('nope', model=FakeNetwork())
    assert type(make_runner('superdec', model=FakeNetwork(), **LIGHT)) is SuperDecRunner
    assert type(make_runner('superflex', model=FakeNetwork(), **LIGHT)) is SuperFlexRunner


def box_on_table(rng, half=(0.04, 0.03, 0.05), count=4000):
    """Sample the visible faces (top and two sides) of a box resting on the plane z = 0."""
    half = np.asarray(half)
    pts = rng.uniform(-1.0, 1.0, (count, 3)) * half
    face = rng.choice(3, count)
    pts[face == 0, 2] = half[2]
    pts[face == 1, 0] = -half[0]
    pts[face == 2, 1] = -half[1]
    return pts + [0.0, 0.0, half[2]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='PVCNN needs CUDA')
@pytest.mark.parametrize('backend', ['superdec', 'superflex'])
def test_real_checkpoint_on_a_box(backend):
    root = os.path.join(REPO_ROOT, backend)
    if not os.path.isdir(root):
        pytest.skip(f'{backend}/ checkout not found')
    runner = make_runner(backend, repo_root=REPO_ROOT, profile=True)
    points = box_on_table(np.random.default_rng(0))
    result = runner([points], (np.array([0.0, 0.0, 1.0]), 0.0))[0]

    assert result['scale'].shape[0] >= 1
    assert all(np.isfinite(v).all() for v in result.values())
    assert ('bending_k' in result) == (backend == 'superflex')
    params = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in result.items()}
    error = dsq.radial_distance(torch.as_tensor(points), params).amin(0).mean()
    assert error < 0.01, f'mean radial error {1000 * float(error):.1f} mm on an 8 cm box'
    assert runner.last_timings['network'] > 0.0
