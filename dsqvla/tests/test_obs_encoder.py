"""CPU tests for the observation encoder, with a stub in place of DINOv2."""
import pytest
import torch
from torch import nn

from dsqvla.policy.action_expert import ActionExpert
from dsqvla.policy.diffusion_policy import DiffusionPolicy
from dsqvla.policy.obs_encoder import ObsEncoder

IMAGE_SIZE, N_PATCHES, STATE_DIM, WIDTH = 28, 4, 8, 32


class StubDino(nn.Module):
    """DINOv2's interface on a single patch convolution."""

    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.conv = nn.Conv2d(3, embed_dim, kernel_size=14, stride=14)
        self.dropout = nn.Dropout(0.5)

    def get_intermediate_layers(self, images, n):
        return [self.dropout(self.conv(images).flatten(2).transpose(1, 2))] * n


def make_encoder(wrist, image_size=IMAGE_SIZE):
    torch.manual_seed(0)
    return ObsEncoder(StubDino(16), StubDino(24) if wrist else None, state_dim=STATE_DIM,
                      image_size=image_size, width=WIDTH)


def make_obs(wrist, batch=2, image_size=IMAGE_SIZE):
    generator = torch.Generator().manual_seed(1)
    image = (batch, 3, image_size, image_size)
    obs = {'fixed_rgb': torch.rand(image, generator=generator),
           'target_mask': torch.zeros(batch, 1, image_size, image_size),
           'state': torch.rand(batch, STATE_DIM, generator=generator)}
    if wrist:
        obs['wrist_rgb'] = torch.rand(image, generator=generator)
    return obs


@pytest.mark.parametrize('wrist, expected', [(False, 1370), (True, 2739)])
def test_token_count_at_the_real_image_size(wrist, expected):
    encoder = make_encoder(wrist, image_size=518)

    tokens = encoder(make_obs(wrist, batch=1, image_size=518))

    assert encoder.n_tokens == expected
    assert tokens.shape == (1, expected, WIDTH)


def test_fixed_camera_encoder_has_no_wrist_weights():
    assert any('wrist' in name for name in make_encoder(wrist=True).state_dict())
    assert not any('wrist' in name for name in make_encoder(wrist=False).state_dict())


@pytest.mark.parametrize('name, token', [('fixed_rgb', 0), ('target_mask', 0),
                                         ('wrist_rgb', N_PATCHES), ('state', -1)])
def test_every_input_reaches_its_own_tokens(name, token):
    encoder, obs = make_encoder(wrist=True).eval(), make_obs(wrist=True)
    before = encoder(obs)

    after = encoder({**obs, name: 1 - obs[name]})

    changed = (before != after).any(dim=-1).any(dim=0)
    block = {0: slice(0, N_PATCHES), N_PATCHES: slice(N_PATCHES, 2 * N_PATCHES),
             -1: slice(2 * N_PATCHES, None)}[token]
    assert changed[block].all()
    assert changed.sum() == changed[block].numel()


def test_rejects_observations_that_do_not_match_the_cameras():
    with pytest.raises(ValueError, match='fixed camera only'):
        make_encoder(wrist=False)(make_obs(wrist=True))
    with pytest.raises(ValueError, match="'wrist_rgb' is missing"):
        make_encoder(wrist=True)(make_obs(wrist=False))


def test_rejects_a_wrong_state_size():
    obs = {**make_obs(wrist=False), 'state': torch.zeros(2, 13)}

    with pytest.raises(ValueError, match=r"'state' must be \(B, 8\), got \(2, 13\)"):
        make_encoder(wrist=False)(obs)


def test_dinov2_stays_frozen_and_in_eval_mode():
    encoder = make_encoder(wrist=True).train()

    encoder(make_obs(wrist=True)).square().mean().backward()

    for backbone in (encoder.fixed_backbone.dinov2, encoder.wrist_backbone.dinov2):
        assert not backbone.dropout.training
        assert all(p.grad is None for p in backbone.parameters())
    trained = [p for name, p in encoder.named_parameters() if 'dinov2' not in name]
    assert all(p.grad is not None for p in trained)


@pytest.mark.parametrize('wrist', [False, True])
def test_full_policy_runs_with_either_camera_setup(wrist):
    encoder, obs = make_encoder(wrist), make_obs(wrist)
    policy = DiffusionPolicy(encoder, ActionExpert(8, 4, encoder.n_tokens, width=WIDTH, depth=1,
                                                   n_heads=2))
    actions = torch.rand(2, 4, 8)
    policy.action_scaler.fit(actions.flatten(0, 1))

    assert policy(obs, actions).isfinite()
    assert policy.predict_action(obs).shape == actions.shape
