"""CPU tests for the policy configuration: variants, injection sites and real records."""

import numpy as np
from omegaconf.errors import OmegaConfBaseException
import pytest
import torch

from dsqvla.decomposition.sq_records import SUPERQUADRIC_DTYPE
from dsqvla.policy.build import build_feature_scaling, build_policy, load_config
from dsqvla.policy.sq_features import superquadric_features
from dsqvla.tests.test_obs_encoder import make_obs as make_camera_obs, StubDino

SMALL = ['obs_encoder.image_size=28', 'expert.width=32', 'expert.horizon=4', 'expert.n_heads=2',
         'expert.depth=2', 'injector.start_block=1', 'injector.n_blocks=2',
         'diffusion.inference_steps=2']


def stub_backbone(name):
    return StubDino({'dinov2_vitb14': 16, 'dinov2_vitl14': 24}[name])


def test_default_config_is_the_single_view_policy():
    with torch.device('meta'):
        policy = build_policy(load_config(), stub_backbone)

    assert not policy.obs_encoder.use_wrist_camera
    assert list(policy.injector.sites) == [9, 10, 11, 12]
    assert sum(p.numel() for p in policy.expert.blocks.parameters()) == 12 * 10_499_584


def test_zero_blocks_builds_the_base_policy():
    policy = build_policy(load_config(SMALL + ['injector.n_blocks=0']), stub_backbone)

    assert policy.injector is None
    assert not any('injector' in name for name in policy.state_dict())


def test_misspelt_override_is_refused():
    with pytest.raises(OmegaConfBaseException):
        load_config(['injector.num_blocks=2'])


@pytest.mark.parametrize('wrist', [False, True])
def test_records_to_actions_with_either_camera_setup(wrist):
    config = load_config(SMALL + [f'obs_encoder.use_wrist_camera={wrist}'])
    policy = build_policy(config, stub_backbone).eval()
    policy.action_scaler.fit(torch.tensor([[-1.0] * 8, [1.0] * 8]))
    records = np.zeros(2, SUPERQUADRIC_DTYPE)
    for name, value in dict(z=0.7, qw=1, sx=0.02, sy=0.02, sz=0.05, eps_prof=1,
                            eps_sect=1).items():
        records[name] = value
    features, mask = superquadric_features(records, build_feature_scaling(config))
    obs = make_camera_obs(wrist, batch=1)
    obs.update(sq_features=torch.from_numpy(features)[None], sq_mask=torch.from_numpy(mask)[None])

    assert policy.predict_action(obs).shape == (1, 4, 8)


def test_feature_scaling_brings_a_typical_object_near_unit_range():
    scaling = build_feature_scaling(load_config())

    assert list(scaling.position_centre) == [0.0, 0.0, 0.75]
    assert abs(np.log(0.02) - scaling.log_size_centre) < scaling.log_size_scale
