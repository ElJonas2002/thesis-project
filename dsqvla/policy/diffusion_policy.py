"""
Diffusion policy around the action expert: training loss and action sampling.

The settings follow the DexGraspVLA controller: noise prediction, a squared-cosine schedule with
50 training steps, 16 DDIM steps at inference, and actions scaled to [-1, 1].
"""
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from scipy.optimize import linear_sum_assignment
from torch import nn

# An action dimension that moves less than this in the data is centred but not stretched.
MIN_ACTION_RANGE = 1e-4


class ActionScaler(nn.Module):
    """Maps each action dimension's range in the training data to [-1, 1], and back."""

    def __init__(self, action_dim):
        super().__init__()
        self.register_buffer('centre', torch.zeros(action_dim))
        self.register_buffer('half_range', torch.ones(action_dim))
        self.register_buffer('fitted', torch.tensor(False))

    def fit(self, actions):
        """`actions` (N, action_dim): every action of the training set."""
        low, high = actions.amin(dim=0), actions.amax(dim=0)
        half_range = (high - low) / 2
        self.centre.copy_((high + low) / 2)
        self.half_range.copy_(half_range.where(high - low >= MIN_ACTION_RANGE, 1.0))
        self.fitted.fill_(True)

    def scale(self, actions):
        self._check_fitted()
        return (actions - self.centre) / self.half_range

    def unscale(self, scaled):
        self._check_fitted()
        return scaled * self.half_range + self.centre

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError('ActionScaler needs fit() or a trained checkpoint before use')


def match_noise(actions, noise):
    """
    Reorder the batch's `noise` to minimise its total distance to `actions`.

    Shorter paths between noise and data make the denoising easier to learn.
    """
    distance = torch.cdist(actions.flatten(1), noise.flatten(1))
    _, order = linear_sum_assignment(distance.float().cpu().numpy())
    return noise[torch.from_numpy(order).to(noise.device)]


class DiffusionPolicy(nn.Module):
    """
    Observations to action chunks.

    `obs_encoder` maps the observation dict to condition tokens (B, n_cond_tokens, width) for the
    `expert`. With an `injector` (SQInjector), the observation also needs `sq_features` and
    `sq_mask`, batched outputs of `superquadric_features`; without one this is the base policy.
    """

    def __init__(self, obs_encoder, expert, injector=None, train_steps=50, inference_steps=16):
        super().__init__()
        if injector and (injector.width, injector.depth) != (expert.width, len(expert.blocks)):
            raise ValueError(f'the injector was built for {injector.depth} blocks of width '
                             f'{injector.width}, the expert has {len(expert.blocks)} of width '
                             f'{expert.width}')
        self.obs_encoder = obs_encoder
        self.expert = expert
        self.injector = injector
        self.base_frozen = False
        self.action_scaler = ActionScaler(expert.action_dim)
        self.inference_steps = inference_steps
        self.scheduler = DDIMScheduler(
            num_train_timesteps=train_steps, beta_start=1e-4, beta_end=0.02,
            beta_schedule='squaredcos_cap_v2', clip_sample=True, set_alpha_to_one=True,
            steps_offset=0, prediction_type='epsilon')

    def freeze_base(self):
        """
        Train only the injector from now on.

        The base also stays in eval mode, whatever `train()` is asked: its dropout and colour
        jitter would otherwise keep changing the outputs that the injector learns to correct.
        The frozen state is not saved with the weights: call this again after loading them.
        """
        if self.injector is None:
            raise RuntimeError('a policy without an injector has nothing left to train')
        self.obs_encoder.requires_grad_(False)
        self.expert.requires_grad_(False)
        self.base_frozen = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.base_frozen:
            self.obs_encoder.eval()
            self.expert.eval()
        return self

    def _encode_geometry(self, obs):
        if self.injector is None:
            return None
        missing = {'sq_features', 'sq_mask'} - obs.keys()
        if missing:
            raise ValueError(f'the injector needs {sorted(missing)} in the observation')
        return self.injector.encoder(obs['sq_features'], obs['sq_mask'])

    def forward(self, obs, actions):
        """Training loss for expert `actions` (B, horizon, action_dim) in robot units."""
        scaled = self.action_scaler.scale(actions)
        noise = match_noise(scaled, torch.randn_like(scaled))
        timestep = torch.randint(self.scheduler.config.num_train_timesteps, (len(scaled),),
                                 device=scaled.device)
        noisy = self.scheduler.add_noise(scaled, noise, timestep)
        predicted = self.expert(noisy, timestep, self.obs_encoder(obs), self.injector,
                                self._encode_geometry(obs))
        return F.mse_loss(predicted, noise)

    @torch.no_grad()
    def predict_action(self, obs, generator=None):
        """Sample an action chunk (B, horizon, action_dim) in robot units."""
        cond, geometry = self.obs_encoder(obs), self._encode_geometry(obs)
        batch = len(cond)
        sample = torch.randn(batch, self.expert.horizon, self.expert.action_dim,
                             device=cond.device, generator=generator)
        self.scheduler.set_timesteps(self.inference_steps)
        for step in self.scheduler.timesteps:
            noise = self.expert(sample, step.to(cond.device).expand(batch), cond,
                                self.injector, geometry)
            sample = self.scheduler.step(noise, step, sample).prev_sample
        return self.action_scaler.unscale(sample)
