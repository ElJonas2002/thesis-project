"""
Superquadric injector: adds object geometry to the action tokens of a trained action expert.

After PointVLA (Li et al., IEEE RA-L 11(3), 2026), which injects point clouds the same way: a side
branch runs next to consecutive blocks of a frozen expert, and its outputs are added after each of
them through layers that start at zero. Before training, the policy is therefore exactly the base.

PointVLA has no public code, and its paper does not detail the adapter or the injection blocks;
those are our design. Only the output layers start at zero. PointVLA also starts its input layer
at zero, which here delayed and weakened the gradient of the superquadric encoder.
"""
from typing import NamedTuple

import torch
from torch import nn

from dsqvla.policy.sq_features import N_FEATURES


class Geometry(NamedTuple):
    """One object per sample, encoded."""

    embedding: torch.Tensor  # (B, width)
    present: torch.Tensor    # (B, 1, 1) bool: False if the object has no primitives


def _bottleneck(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))


class SuperquadricEncoder(nn.Module):
    """
    A set of primitives to one vector: a shared MLP, then the maximum over the real primitives.

    The result does not depend on the order or the number of padding rows.
    """

    def __init__(self, embed_dim, width):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(N_FEATURES, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim),
            nn.GELU(), nn.Linear(embed_dim, embed_dim))
        self.project = nn.Linear(embed_dim, width)

    def forward(self, features, mask):
        """`features` (B, P, N_FEATURES) and bool `mask` (B, P), True for real primitives."""
        encoded = self.mlp(features).masked_fill(~mask[..., None], -torch.inf)
        present = mask.any(dim=1)
        # Without primitives the maximum is -inf; 0 keeps the arithmetic finite, and `present`
        # cancels the injection.
        pooled = encoded.amax(dim=1).where(present[:, None], 0.0)
        return Geometry(self.project(pooled), present[:, None, None])


class InjectionBlock(nn.Module):
    """One step of the side branch, modulated by the geometry, and its output to the expert."""

    def __init__(self, width, bottleneck):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.film = nn.Linear(width, 2 * width)
        self.mlp = _bottleneck(width, bottleneck)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, side, geometry):
        scale, shift = self.film(geometry.embedding)[:, None].chunk(2, dim=-1)
        side = side + self.mlp(self.norm(side) * (1 + scale) + shift)
        return side, self.out(side) * geometry.present


class SQInjector(nn.Module):
    """
    Injects after `n_blocks` consecutive blocks of a `depth`-block expert, from `start_block` on.

    Blocks are counted from 1: start 9 with 4 blocks injects after blocks 9, 10, 11 and 12.
    """

    def __init__(self, width, depth, start_block, n_blocks, embed_dim=128, bottleneck=256):
        super().__init__()
        last = start_block + n_blocks - 1
        if n_blocks < 1 or start_block < 1 or last > depth:
            raise ValueError(f'the injection must stay within blocks 1 to {depth}, got '
                             f'start_block={start_block}, n_blocks={n_blocks}')
        self.width, self.depth = width, depth
        self.start_block = start_block
        self.sites = range(start_block, last + 1)
        self.encoder = SuperquadricEncoder(embed_dim, width)
        self.adapter = _bottleneck(width, bottleneck)
        self.blocks = nn.ModuleList([InjectionBlock(width, bottleneck) for _ in self.sites])

    def start(self, x, geometry):
        """The side branch's first tokens, from the action tokens entering `start_block`."""
        return self.adapter(x + geometry.embedding[:, None])

    def inject(self, number, x, side, geometry):
        """Action tokens leaving expert block `number`, with the geometry added."""
        side, residual = self.blocks[number - self.start_block](side, geometry)
        return x + residual, side
