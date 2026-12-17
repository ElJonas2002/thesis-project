"""CPU tests for the superquadric injector, inside a small policy."""
import pytest
import torch
from torch import nn

from dsqvla.policy.action_expert import ActionExpert
from dsqvla.policy.diffusion_policy import DiffusionPolicy
from dsqvla.policy.sq_features import MAX_PRIMITIVES, N_FEATURES
from dsqvla.policy.sq_injector import SQInjector

ACTION_DIM, HORIZON, N_TOKENS, WIDTH, DEPTH = 2, 4, 3, 16, 12
BATCH = 3


class TokenEncoder(nn.Module):
    """Stands in for the observation encoder: the observation already holds the tokens."""

    def forward(self, obs):
        return obs['tokens']


def make_policy(start_block=9, n_blocks=4, depth=DEPTH):
    """A base with random weights and dropout, and an untrained injector."""
    torch.manual_seed(0)
    expert = ActionExpert(ACTION_DIM, HORIZON, N_TOKENS, width=WIDTH, depth=depth, n_heads=2,
                          dropout=0.1)
    injector = SQInjector(WIDTH, depth, start_block, n_blocks, embed_dim=8, bottleneck=8)
    policy = DiffusionPolicy(TokenEncoder(), expert, injector, inference_steps=4)
    policy.action_scaler.fit(torch.tensor([[-1.0] * ACTION_DIM, [1.0] * ACTION_DIM]))
    return policy.eval()


def make_obs():
    """Three objects with 4, 1 and 16 primitives."""
    generator = torch.Generator().manual_seed(1)
    mask = torch.arange(MAX_PRIMITIVES) < torch.tensor([[4], [1], [MAX_PRIMITIVES]])
    features = torch.randn(BATCH, MAX_PRIMITIVES, N_FEATURES, generator=generator)
    return {'tokens': torch.randn(BATCH, N_TOKENS, WIDTH, generator=generator),
            'sq_features': features * mask[..., None], 'sq_mask': mask}


def sample(policy, obs):
    return policy.predict_action(obs, torch.Generator().manual_seed(2))


def base_sample(policy, obs):
    return sample(DiffusionPolicyWithoutInjector(policy), obs)


class DiffusionPolicyWithoutInjector(DiffusionPolicy):
    """The same base weights, with no injector."""

    def __init__(self, policy):
        super().__init__(policy.obs_encoder, policy.expert,
                         inference_steps=policy.inference_steps)
        self.action_scaler = policy.action_scaler


def open_outputs(policy):
    """Give the zero output layers weights, as training would."""
    torch.manual_seed(3)
    for block in policy.injector.blocks:
        nn.init.normal_(block.out.weight, std=0.5)
    return policy


def train_injector(policy, obs, steps):
    policy.freeze_base()
    policy.train()
    optimiser = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(steps):
        loss = policy(obs, torch.rand(BATCH, HORIZON, ACTION_DIM))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


def test_untrained_injector_gives_exactly_the_base_actions():
    policy, obs = make_policy(), make_obs()

    assert torch.equal(sample(policy, obs), base_sample(policy, obs))


def test_geometry_changes_the_actions_once_the_outputs_open():
    policy, obs = open_outputs(make_policy()), make_obs()
    other = {**obs, 'sq_features': obs['sq_features'] + 1.0}

    assert (sample(policy, obs) != sample(policy, other)).flatten(1).any(dim=1).all()


def test_primitive_order_does_not_matter():
    policy, obs = open_outputs(make_policy()), make_obs()
    order = torch.randperm(MAX_PRIMITIVES, generator=torch.Generator().manual_seed(4))
    shuffled = {**obs, **{name: obs[name][:, order] for name in ('sq_features', 'sq_mask')}}

    torch.testing.assert_close(sample(policy, obs), sample(policy, shuffled))


def test_padding_content_does_not_matter():
    policy, obs = open_outputs(make_policy()), make_obs()
    padded = {**obs, 'sq_features': obs['sq_features'].where(obs['sq_mask'][..., None], 99.0)}

    assert torch.equal(sample(policy, obs), sample(policy, padded))


def test_object_without_primitives_gets_exactly_the_base_action():
    policy, obs = make_policy(), make_obs()
    train_injector(policy, obs, steps=5)
    obs['sq_mask'][1] = False

    injected, base = sample(policy.eval(), obs), base_sample(policy, obs)

    assert torch.equal(injected[1], base[1])
    assert not torch.equal(injected[0], base[0])


def test_training_with_an_empty_object_keeps_gradients_finite():
    policy, obs = make_policy(), make_obs()
    obs['sq_mask'][1] = False

    train_injector(policy, obs, steps=3)

    assert all(p.isfinite().all() and p.grad.isfinite().all()
               for p in policy.injector.parameters())


def test_training_the_injector_leaves_the_base_untouched():
    policy, obs = make_policy(), make_obs()
    base = {name: value.clone() for name, value in policy.expert.state_dict().items()}
    injector = {name: value.clone() for name, value in policy.injector.state_dict().items()}

    train_injector(policy, obs, steps=10)

    assert policy.training and policy.injector.training
    assert not any(module.training for module in policy.expert.modules())
    assert all(torch.equal(value, base[name])
               for name, value in policy.expert.state_dict().items())
    assert all(not torch.equal(value, injector[name])
               for name, value in policy.injector.state_dict().items())


def test_superquadric_encoder_learns_from_the_second_step():
    policy, obs = make_policy(), make_obs()

    train_injector(policy, obs, steps=2)

    assert all(p.grad.abs().max() > 0 for p in policy.injector.encoder.parameters())


def test_missing_superquadrics_are_reported():
    with pytest.raises(ValueError, match="'sq_features', 'sq_mask'"):
        make_policy().predict_action({'tokens': torch.zeros(1, N_TOKENS, WIDTH)})


def test_base_policy_cannot_be_frozen():
    with pytest.raises(RuntimeError, match='nothing left to train'):
        DiffusionPolicyWithoutInjector(make_policy()).freeze_base()


def test_injector_must_fit_the_expert():
    policy = make_policy()

    with pytest.raises(ValueError, match='built for 6 blocks'):
        DiffusionPolicy(policy.obs_encoder, policy.expert, SQInjector(WIDTH, 6, 1, 1))


ALL_SITES = [(start, count) for start in range(1, DEPTH + 1)
             for count in range(1, DEPTH - start + 2)]


def block_outputs(policy, obs, with_injector):
    """Action tokens leaving each expert block, in one denoising step."""
    outputs = []
    hooks = [block.register_forward_hook(lambda module, args, output: outputs.append(output))
             for block in policy.expert.blocks]
    generator = torch.Generator().manual_seed(5)
    noisy = torch.randn(BATCH, HORIZON, ACTION_DIM, generator=generator)
    injection = ()
    if with_injector:
        injection = (policy.injector, policy.injector.encoder(obs['sq_features'], obs['sq_mask']))
    with torch.no_grad():
        policy.expert(noisy, torch.full((BATCH,), 10), obs['tokens'], *injection)
    for hook in hooks:
        hook.remove()
    return outputs


def test_twelve_blocks_have_78_valid_placements():
    assert len(ALL_SITES) == 78


@pytest.mark.parametrize('start_block, n_blocks', ALL_SITES)
def test_every_placement_starts_equal_to_the_base(start_block, n_blocks):
    policy, obs = make_policy(start_block, n_blocks), make_obs()

    assert len(policy.injector.blocks) == n_blocks
    assert torch.equal(sample(policy, obs), base_sample(policy, obs))


@pytest.mark.parametrize('start_block, n_blocks', [(1, 1), (1, 12), (5, 3), (9, 4), (12, 1)])
def test_injection_happens_after_exactly_the_chosen_blocks(start_block, n_blocks, monkeypatch):
    policy, obs = open_outputs(make_policy(start_block, n_blocks)), make_obs()
    calls = []
    inject = policy.injector.inject
    monkeypatch.setattr(policy.injector, 'inject', lambda number, x, side, geometry: (
        calls.append((number, x)), inject(number, x, side, geometry))[1])

    base = block_outputs(policy, obs, with_injector=False)
    injected = block_outputs(policy, obs, with_injector=True)

    assert [number for number, _ in calls] == list(range(start_block, start_block + n_blocks))
    # Each injection received the output of the block it is named after.
    assert all(x is injected[number - 1] for number, x in calls)
    # Up to and including `start_block` the base runs undisturbed; every later block does not.
    changed = [not torch.equal(a, b) for a, b in zip(base, injected)]
    assert changed == [number > start_block for number in range(1, DEPTH + 1)]


@pytest.mark.parametrize('start_block, n_blocks', [(0, 4), (10, 4), (13, 1), (9, -1), (9, 0)])
def test_placements_outside_the_expert_are_refused(start_block, n_blocks):
    with pytest.raises(ValueError, match=f'blocks 1 to 12, got start_block={start_block}, '
                                         f'n_blocks={n_blocks}'):
        SQInjector(WIDTH, DEPTH, start_block, n_blocks)


class LearnedTokenEncoder(nn.Module):
    """An observation encoder with weights and dropout, as the real one has."""

    def __init__(self):
        super().__init__()
        self.layer, self.dropout = nn.Linear(WIDTH, WIDTH), nn.Dropout(0.5)

    def forward(self, obs):
        return self.dropout(self.layer(obs['tokens']))


def test_freezing_also_freezes_the_observation_encoder():
    policy = make_policy()
    policy = DiffusionPolicy(LearnedTokenEncoder(), policy.expert, policy.injector)

    policy.freeze_base()
    policy.train()

    assert not any(p.requires_grad for p in policy.obs_encoder.parameters())
    assert not any(module.training for module in policy.obs_encoder.modules())


def test_sampling_records_no_gradients():
    policy, obs = make_policy(), make_obs()

    assert not sample(policy, obs).requires_grad


def test_side_branch_carries_over_from_block_to_block(monkeypatch):
    policy, obs = open_outputs(make_policy(3, 4)), make_obs()
    starts, sides = [], []
    start, inject = policy.injector.start, policy.injector.inject

    def record_start(x, geometry):
        starts.append(start(x, geometry))
        return starts[-1]

    def record_inject(number, x, side, geometry):
        out = inject(number, x, side, geometry)
        sides.append((side, out[1]))
        return out

    monkeypatch.setattr(policy.injector, 'start', record_start)
    monkeypatch.setattr(policy.injector, 'inject', record_inject)
    block_outputs(policy, obs, with_injector=True)

    assert len(starts) == 1 and sides[0][0] is starts[0]
    assert all(sides[k][0] is sides[k - 1][1] for k in range(1, len(sides)))


def test_repeating_a_primitive_does_not_change_the_geometry():
    """Max-pooling: a copy of a primitive adds nothing, as it would with a sum."""
    encoder = make_policy().injector.encoder
    features, mask = make_obs()['sq_features'][:1], torch.zeros(1, MAX_PRIMITIVES, dtype=torch.bool)
    mask[0, :2] = True
    repeated, repeated_mask = features.clone(), mask.clone()
    repeated[0, 2], repeated_mask[0, 2] = features[0, 0], True

    with torch.no_grad():
        once, twice = encoder(features, mask), encoder(repeated, repeated_mask)

    assert torch.allclose(once.embedding, twice.embedding)
