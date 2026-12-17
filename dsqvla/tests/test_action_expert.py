"""CPU tests for the action expert: parity with DexGraspVLA's and its full-size layout."""
from pathlib import Path

import numpy as np
import pytest
import torch
from timm.layers import RmsNorm

from dsqvla.policy import action_expert
from dsqvla.policy.action_expert import ActionExpert

FIXTURE = Path(__file__).parent / 'fixtures' / 'action_expert_golden.npz'
PARITY_ATOL = 1e-5


@pytest.fixture(scope='module')
def golden():
    with np.load(FIXTURE) as data:
        return {name: torch.from_numpy(data[name]) for name in data.files if name != 'source'}


def run_golden(golden):
    expert = ActionExpert(action_dim=5, horizon=8, n_cond_tokens=11, width=64, depth=3, n_heads=4)
    expert.load_state_dict({name.removeprefix('weights/'): value
                            for name, value in golden.items() if name.startswith('weights/')})
    with torch.no_grad():
        return expert.eval()(golden['sample'], golden['timestep'], golden['cond'])


def test_outputs_match_dexgraspvla(golden):
    torch.testing.assert_close(run_golden(golden), golden['expected'], rtol=0, atol=PARITY_ATOL)


def test_parity_check_detects_the_new_timm_norm(golden, monkeypatch):
    monkeypatch.setattr(action_expert, 'SimpleNorm', RmsNorm)

    difference = (run_golden(golden) - golden['expected']).abs().max()

    assert difference > 100 * PARITY_ATOL


def test_full_size_matches_dexgraspvla_layout():
    with torch.device('meta'):
        expert = ActionExpert(action_dim=13, horizon=64, n_cond_tokens=2739)

    assert sum(p.numel() for p in expert.parameters()) == 130_207_757
    # DexGraspVLA has 264 entries; its empty `_dummy_variable` has no counterpart here.
    assert len(expert.state_dict()) == 263


def test_dropout_acts_only_in_training_mode():
    torch.manual_seed(0)
    expert = ActionExpert(action_dim=2, horizon=4, n_cond_tokens=3, width=16, depth=1, n_heads=2)
    inputs = torch.randn(2, 4, 2), torch.tensor([1, 5]), torch.randn(2, 3, 16)

    assert torch.equal(expert.eval()(*inputs), expert(*inputs))
    assert not torch.equal(expert.train()(*inputs), expert(*inputs))
