"""CPU tests for the diffusion policy: action scaling, noise matching, loss and sampling."""
import pytest
import torch
from torch import nn

from dsqvla.policy.action_expert import ActionExpert
from dsqvla.policy.diffusion_policy import ActionScaler, DiffusionPolicy, match_noise

ACTION_DIM, HORIZON, N_TOKENS, WIDTH = 2, 4, 3, 32


class TokenEncoder(nn.Module):
    """Stands in for the observation encoder: the observation already holds the tokens."""

    def forward(self, obs):
        return obs['tokens']


def make_policy():
    torch.manual_seed(0)
    expert = ActionExpert(ACTION_DIM, HORIZON, N_TOKENS, width=WIDTH, depth=2, n_heads=2,
                          dropout=0.0)
    return DiffusionPolicy(TokenEncoder(), expert)


def test_scaler_maps_the_data_range_to_unit_and_back():
    actions = torch.tensor([[0.0, 5.0, 7.0], [4.0, -5.0, 7.0], [1.0, 0.0, 7.0]])
    scaler = ActionScaler(3)
    scaler.fit(actions)

    scaled = scaler.scale(actions)

    assert scaled[:, :2].amin() == -1 and scaled[:, :2].amax() == 1
    assert torch.equal(scaled[:, 2], torch.zeros(3))  # a constant dimension does not blow up
    torch.testing.assert_close(scaler.unscale(scaled), actions)


def test_scaler_refuses_to_run_before_fit():
    with pytest.raises(RuntimeError, match='fit'):
        ActionScaler(2).scale(torch.zeros(1, 2))


def test_scaler_is_restored_from_a_checkpoint():
    trained, restored = make_policy(), make_policy()
    trained.action_scaler.fit(torch.tensor([[0.0, 1.0], [2.0, 9.0]]))

    restored.load_state_dict(trained.state_dict())

    assert restored.action_scaler.fitted
    assert torch.equal(restored.action_scaler.centre, torch.tensor([1.0, 5.0]))


def test_match_noise_reorders_to_the_nearest_actions():
    actions = torch.tensor([[[0.0]], [[10.0]], [[20.0]]])
    noise = torch.tensor([[[19.0]], [[1.0]], [[11.0]]])

    assert match_noise(actions, noise).flatten().tolist() == [1.0, 11.0, 19.0]


def test_same_seed_gives_the_same_actions_within_the_data_range():
    policy = make_policy().eval()
    policy.action_scaler.fit(torch.tensor([[100.0, -1.0], [102.0, 1.0]]))
    obs = {'tokens': torch.randn(3, N_TOKENS, WIDTH)}

    first, second = (policy.predict_action(obs, torch.Generator().manual_seed(7))
                     for _ in range(2))

    assert first.shape == (3, HORIZON, ACTION_DIM)
    assert torch.equal(first, second)
    assert (first[..., 0] >= 100 - 1e-3).all() and (first[..., 0] <= 102 + 1e-3).all()


def test_training_learns_to_reproduce_one_batch():
    policy = make_policy()
    actions = 3 + 2 * torch.rand(4, HORIZON, ACTION_DIM)
    obs = {'tokens': torch.randn(4, N_TOKENS, WIDTH)}
    policy.action_scaler.fit(actions.flatten(0, 1))
    optimiser = torch.optim.AdamW(policy.parameters(), lr=2e-3)

    def mean_error():
        return (policy.predict_action(obs, torch.Generator().manual_seed(0))
                - actions).abs().mean()

    before, losses = mean_error(), []
    for _ in range(2000):
        loss = policy(obs, actions)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    assert sum(losses[-200:]) / 200 < 0.1 * losses[0]
    assert mean_error() < 0.25 * before
