"""
Action expert: a diffusion transformer that predicts the noise in a chunk of robot actions.

Same architecture as the DexGraspVLA controller (Zhong et al., arXiv 2502.20900), whose blocks are
RDT's. This code is adapted from RDT, `models/rdt/blocks.py` of
github.com/thu-ml/RoboticsDiffusionTransformer @ cd79363 (MIT, see LICENSE). DexGraspVLA has no
licence, so its code is not copied; test_action_expert.py checks that the outputs are equal.

- Parameter names are DexGraspVLA's, so its checkpoints can be mapped onto this model.
- Normalisation is timm's `SimpleNorm`. DexGraspVLA used timm 1.0.12, where `RmsNorm` divided by
  the standard deviation; newer versions divide by the root mean square. The weights load either
  way, but the outputs differ.
- DexGraspVLA's random attention masks (off in its config) and attention-map export are left out.
"""
import math

import torch
import torch.nn.functional as F
from timm.layers import Mlp, SimpleNorm
from timm.models.vision_transformer import Attention
from torch import nn

NORM_EPS = 1e-6
INIT_STD = 0.02


class TimestepEmbedder(nn.Module):
    """Sinusoidal features of the diffusion step, then an MLP: (B,) -> (B, width)."""

    def __init__(self, width, n_frequencies=128, max_period=10000.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_frequencies, width), nn.SiLU(), nn.Linear(width, width))
        exponent = torch.arange(n_frequencies, dtype=torch.float32) / n_frequencies
        self.register_buffer('frequencies', torch.exp(-math.log(max_period) * exponent),
                             persistent=False)

    def forward(self, timestep):
        phase = timestep[:, None].float() * self.frequencies
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=-1))


class CrossAttention(nn.Module):
    """Action tokens (B, T, D) attend to condition tokens (B, L, D)."""

    def __init__(self, width, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.q_norm = SimpleNorm(width // n_heads, eps=NORM_EPS)
        self.k_norm = SimpleNorm(width // n_heads, eps=NORM_EPS)
        self.proj = nn.Linear(width, width)
        self.dropout = dropout

    def forward(self, x, cond):
        def split_heads(tokens):
            return tokens.unflatten(-1, (self.n_heads, -1)).transpose(1, 2)

        key, value = map(split_heads, self.kv(cond).chunk(2, dim=-1))
        query = split_heads(self.q(x))
        dropout = self.dropout if self.training else 0.0
        attended = F.scaled_dot_product_attention(
            self.q_norm(query), self.k_norm(key), value, dropout_p=dropout)
        return F.dropout(self.proj(attended.transpose(1, 2).flatten(2)), dropout)


class RDTBlock(nn.Module):
    """Pre-norm self-attention, cross-attention to the condition, and feed-forward."""

    def __init__(self, width, n_heads, dropout):
        super().__init__()
        self.norm1 = SimpleNorm(width, eps=NORM_EPS)
        self.attn = Attention(width, num_heads=n_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=dropout, proj_drop=dropout, norm_layer=SimpleNorm)
        self.norm2 = SimpleNorm(width, eps=NORM_EPS)
        self.cross_attn = CrossAttention(width, n_heads, dropout)
        self.norm3 = SimpleNorm(width, eps=NORM_EPS)
        self.ffn = Mlp(width, hidden_features=width, act_layer=lambda: nn.GELU(approximate='tanh'))

    def forward(self, x, cond):
        x = x + self.attn(self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), cond)
        return x + self.ffn(self.norm3(x))


class ActionExpert(nn.Module):
    """
    Noise prediction for an action chunk, conditioned on observation tokens and the diffusion step.

    `n_cond_tokens` is the number of observation tokens; the expert adds one for the step.
    """

    def __init__(self, action_dim, horizon, n_cond_tokens, width=1024, depth=12, n_heads=8,
                 dropout=0.1):
        super().__init__()
        self.action_dim, self.horizon, self.width = action_dim, horizon, width
        self.input_emb = nn.Linear(action_dim, width)
        self.pos_emb = nn.Parameter(torch.empty(1, horizon, width))
        self.time_emb = TimestepEmbedder(width)
        self.cond_pos_emb = nn.Parameter(torch.empty(1, n_cond_tokens + 1, width))
        self.blocks = nn.ModuleList([RDTBlock(width, n_heads, dropout) for _ in range(depth)])
        self.ln_f = SimpleNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, action_dim)
        self._initialise()

    def _initialise(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=INIT_STD)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.pos_emb, std=INIT_STD)
        nn.init.normal_(self.cond_pos_emb, std=INIT_STD)

    def forward(self, noisy_actions, timestep, cond, injector=None, geometry=None):
        """
        `noisy_actions` (B, horizon, action_dim), `timestep` (B,) and `cond` (B, n_cond_tokens,
        width) -> predicted noise, shaped like `noisy_actions`.

        An `SQInjector` adds `geometry`, the output of its encoder, after the blocks it covers.
        """
        x = self.input_emb(noisy_actions) + self.pos_emb
        cond = torch.cat([cond, self.time_emb(timestep)[:, None]], dim=1) + self.cond_pos_emb
        sites = injector.sites if injector is not None else ()
        side = None
        for number, block in enumerate(self.blocks, start=1):
            if number in sites and side is None:
                side = injector.start(x, geometry)
            x = block(x, cond)
            if number in sites:
                x, side = injector.inject(number, x, side, geometry)
        return self.head(self.ln_f(x))
