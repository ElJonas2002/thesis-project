"""
CPU tests for the vendored SuperFlex package (PLAN-DSQ-03 W3.4 c).

The numerical parity with upstream needs the CUDA-only PVCNN ops and lives in
test_superflex_parity.py; these tests cover what runs without a GPU: building, strict loading,
refused options, output layout, the lazy extension build and the inference-only guard.
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from dsqvla.decomposition.superflex import load_superflex, SuperFlex
from dsqvla.decomposition.superflex.pvcnn import ops
from dsqvla.decomposition.superflex_utils import DEFAULT_CHECKPOINT

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_ROOT = DEFAULT_CHECKPOINT.parent
D_MODEL, N_QUERIES = 16, 4


def small_config(extended=True, **decoder_options):
    """A tiny model with the checkpoint config layout."""
    def layer(in_channels):
        return dict(in_channels=in_channels, out_channels=D_MODEL, kernel_size=3, resolution=4,
                    voxelization=dict(normalize=True, eps=0))
    decoder = dict(n_queries=N_QUERIES, n_layers=2, n_heads=1, dim_feedforward=32,
                   masked_attention=False, swapped_attention=False, deep_supervision=False,
                   pos_encoding_type='sinusoidal')
    decoder.update(decoder_options)
    return OmegaConf.create(dict(extended=extended, decoder=decoder, point_encoder=dict(
        l1=layer(3), l2=layer(D_MODEL), l3=layer(D_MODEL))))


class StubEncoder(nn.Module):
    """Stands in for the CUDA-only point encoder: fixed per-point features."""

    def forward(self, points):
        generator = torch.Generator().manual_seed(0)
        return torch.randn(*points.shape[:2], D_MODEL, generator=generator)


@pytest.mark.parametrize('checkpoint', ['robust', 'unsup_robust', 'base'])
def test_checkpoints_load_strictly_on_cpu(checkpoint):
    folder = CHECKPOINT_ROOT / checkpoint
    if not folder.is_dir():
        pytest.skip(f'no checkpoint at {folder}')

    model = load_superflex(folder, 'cpu')

    stored = torch.load(folder / 'ckpt.pt', map_location='cpu', weights_only=True)
    assert set(model.state_dict()) == set(stored['model_state_dict'])
    assert not model.training and not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('option', [dict(masked_attention=True), dict(swapped_attention=True),
                                    dict(pos_encoding_type='learnable')])
def test_options_the_port_does_not_implement_are_refused(option):
    with pytest.raises(ValueError, match='not supported'):
        SuperFlex(small_config(**option))


@pytest.mark.parametrize('extended', [True, False])
def test_forward_returns_the_documented_keys_and_shapes(extended):
    model = SuperFlex(small_config(extended=extended)).eval()
    model.point_encoder = StubEncoder()
    batch, points = 2, 64

    with torch.no_grad():
        out = model(torch.rand(batch, points, 3))

    q = N_QUERIES
    expected = {'scale': (batch, q, 3), 'shape': (batch, q, 2), 'rotate': (batch, q, 3, 3),
                'trans': (batch, q, 3), 'exist': (batch, q, 1), 'assign_matrix': (batch, points, q)}
    if extended:
        expected.update(tapering=(batch, q, 2), bending_k=(batch, q, 3), bending_a=(batch, q, 3))
    assert {key: tuple(value.shape) for key, value in out.items()} == expected
    torch.testing.assert_close(out['assign_matrix'].sum(-1), torch.ones(batch, points))
    rotations = out['rotate']
    torch.testing.assert_close(rotations @ rotations.transpose(-1, -2), torch.eye(3).expand_as(rotations),
                               atol=1e-5, rtol=0)
    assert ((out['shape'] > 0.1) & (out['shape'] < 1.9)).all()


def test_importing_the_package_does_not_build_the_cuda_extension():
    code = ('import sys; import dsqvla.decomposition.superflex; '
            'import dsqvla.decomposition.superflex_utils; '
            "print('torch.utils.cpp_extension' in sys.modules)")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True,
                            text=True, env={'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(REPO_ROOT),
                                            'PATH': '/usr/bin:/bin'}, check=True)
    assert result.stdout.strip() == 'False'


def test_pvcnn_ops_fail_clearly_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    ops._backend.cache_clear()
    try:
        with pytest.raises(RuntimeError, match='need a CUDA GPU'):
            ops.avg_voxelize(torch.zeros(1, 3, 8), torch.zeros(1, 3, 8, dtype=torch.int32), 4)
    finally:
        ops._backend.cache_clear()  # a later GPU test builds (or reloads) the real extension


def test_pvcnn_ops_refuse_to_run_with_gradients():
    features = torch.zeros(1, 3, 8, requires_grad=True)
    with pytest.raises(RuntimeError, match='inference only'):
        ops.avg_voxelize(features, torch.zeros(1, 3, 8, dtype=torch.int32), 4)
