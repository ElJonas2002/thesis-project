"""
The vendored SuperFlex reproduces the upstream code's outputs (PLAN-DSQ-03 W3.4).

`fixtures/superflex_golden.npz` was recorded from the upstream `superflex/` checkout before it
was vendored (generator: code_review/evidence/O3/make_superflex_golden.py). Both sides run with
deterministic cuDNN and TF32 off: with PyTorch's defaults, Conv3d alone varies by about 4e-4
between identical calls. The tolerances are about 3-6 times the remaining run-to-run noise
(at most 1.6e-5 on primitive parameters and 5.9e-5 on assign_matrix).
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from dsqvla.decomposition.superflex import load_superflex
from dsqvla.decomposition.superflex_utils import SuperFlexRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / 'fixtures' / 'superflex_golden.npz'
CHECKPOINT_ROOT = REPO_ROOT / 'superflex' / 'checkpoints'
CHECKPOINTS = ('robust', 'unsup_robust', 'base')
PARAMETER_TOLERANCE = dict(atol=1e-4, rtol=1e-5)
ASSIGNMENT_TOLERANCE = dict(atol=2e-4, rtol=0)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason='the PVCNN ops need a CUDA GPU'),
    pytest.mark.skipif(not CHECKPOINT_ROOT.is_dir(), reason=f'no checkpoints in {CHECKPOINT_ROOT}'),
]


@pytest.fixture(scope='module')
def golden():
    with np.load(GOLDEN) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(autouse=True)
def deterministic_cuda():
    saved = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    yield
    (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
     torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) = saved


def assert_same_alive(actual_exist, expected_exist):
    np.testing.assert_array_equal(actual_exist[..., 0] > 0.5, expected_exist[..., 0] > 0.5)


@pytest.mark.parametrize('checkpoint', CHECKPOINTS)
def test_network_outputs_match_upstream(golden, checkpoint):
    model = load_superflex(CHECKPOINT_ROOT / checkpoint, 'cuda')

    with torch.no_grad():
        out = model(torch.from_numpy(golden['input']).cuda())

    expected_keys = {key.split('/', 1)[1] for key in golden if key.startswith(f'{checkpoint}/')}
    assert set(out) == expected_keys
    assert_same_alive(out['exist'].cpu().numpy(), golden[f'{checkpoint}/exist'])
    for key, value in out.items():
        tolerance = ASSIGNMENT_TOLERANCE if key == 'assign_matrix' else PARAMETER_TOLERANCE
        torch.testing.assert_close(value.cpu(), torch.from_numpy(golden[f'{checkpoint}/{key}']),
                                   msg=lambda message: f'{checkpoint}/{key}: {message}', **tolerance)


def test_runner_results_match_upstream(golden):
    model = load_superflex(CHECKPOINT_ROOT / 'robust', 'cuda')
    runner = SuperFlexRunner(None, None, device='cuda', seed=0, model=model)
    clouds = [golden['runner/cloud0'], golden['runner/cloud1']]
    plane = (golden['runner/plane_normal'], float(golden['runner/plane_offset']))

    results = runner(clouds, plane)

    for index, result in enumerate(results):
        prefix = f'runner/result{index}/'
        expected = {key[len(prefix):]: golden[key] for key in golden if key.startswith(prefix)}
        assert set(result) == set(expected)
        for key, value in result.items():
            np.testing.assert_allclose(value, expected[key], err_msg=f'cloud{index} {key}',
                                       **PARAMETER_TOLERANCE)
