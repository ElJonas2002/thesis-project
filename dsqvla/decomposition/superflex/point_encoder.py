"""
SuperFlex point encoder: three stacked point-voxel convolutions (PVConv, Liu et al. 2019).

Adapted from SuperFlex `superflex/models/point_encoder.py` (github.com/GabrielTavernini/superflex
@ 15b63b2, MIT, see LICENSE). Module and attribute names are upstream's, so its checkpoints load
unchanged. Inference only. Changes from upstream, none of which changes the outputs:

- `StackedPVConv` keeps its layers in a `ModuleList` and passes features and coordinates as two
  arguments; upstream chained a `Sequential` over `(features, coords)` tuples. The parameter
  names (`stacked_pvconv.0...`) are the same.
- `SharedMLP` builds the single layer the checkpoints use; upstream also accepted a list of
  widths and a 2D variant.
- `Voxelization` no longer `detach()`es the coordinates (no gradients at inference), and
  `extra_repr` is gone.
- `PVConv` always devoxelizes in inference mode; upstream passed `self.training`, which is False
  in eval mode.
"""
import torch
from torch import nn

from dsqvla.decomposition.superflex.pvcnn import avg_voxelize, trilinear_devoxelize

GROUP_NORM_GROUPS = 8


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class SharedMLP(nn.Module):
    """Per-point 1x1 convolution, group norm and swish: (B, C_in, N) -> (B, C_out, N)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1),
            nn.GroupNorm(GROUP_NORM_GROUPS, out_channels),
            Swish())

    def forward(self, features):
        return self.layers(features)


class Voxelization(nn.Module):
    """Average point features into an R^3 grid fitted to each cloud."""

    def __init__(self, resolution, normalize=True, eps=0.0):
        super().__init__()
        self.resolution = int(resolution)
        self.normalize = normalize
        self.eps = eps

    def forward(self, features, coords):
        """
        `features` (B, C, N) and `coords` (B, 3, N) give (B, C, R, R, R) voxel features and each
        point's continuous voxel coordinates (B, 3, N), used to interpolate back.
        """
        centred = coords - coords.mean(2, keepdim=True)
        if self.normalize:
            # Scale the cloud's bounding sphere to fill the grid.
            radius = centred.norm(dim=1, keepdim=True).max(dim=2, keepdim=True).values
            unit = centred / (radius * 2.0 + self.eps) + 0.5
        else:
            unit = (centred + 1) / 2.0
        voxel_coords = torch.clamp(unit * self.resolution, 0, self.resolution - 1)
        voxels = avg_voxelize(features, torch.round(voxel_coords).to(torch.int32), self.resolution)
        return voxels, voxel_coords


class PVConv(nn.Module):
    """Voxel branch (two 3D convolutions) plus a per-point branch, summed per point."""

    def __init__(self, config):
        super().__init__()
        self.resolution = config.resolution
        self.voxelization = Voxelization(config.resolution, normalize=config.voxelization.normalize,
                                         eps=config.voxelization.eps)
        padding = config.kernel_size // 2
        self.voxel_layers = nn.Sequential(
            nn.Conv3d(config.in_channels, config.out_channels, config.kernel_size, padding=padding),
            nn.GroupNorm(GROUP_NORM_GROUPS, config.out_channels),
            Swish(),
            nn.Conv3d(config.out_channels, config.out_channels, config.kernel_size, padding=padding),
            nn.GroupNorm(GROUP_NORM_GROUPS, config.out_channels))
        self.point_features = SharedMLP(config.in_channels, config.out_channels)

    def forward(self, features, coords):
        """(B, C_in, N) features at (B, 3, N) coords -> (B, C_out, N) features."""
        voxels, voxel_coords = self.voxelization(features, coords)
        voxels = self.voxel_layers(voxels)
        return (trilinear_devoxelize(voxels, voxel_coords, self.resolution)
                + self.point_features(features))


class StackedPVConv(nn.Module):
    """The point encoder: config sections `l1`, `l2`, `l3`, one PVConv each."""

    def __init__(self, config):
        super().__init__()
        self.stacked_pvconv = nn.ModuleList(PVConv(config[name]) for name in ('l1', 'l2', 'l3'))

    def forward(self, points):
        """(B, N, 3) points -> (B, N, C) per-point features. The first layer's features are the coordinates."""
        coords = points.transpose(1, 2)
        features = coords
        for layer in self.stacked_pvconv:
            features = layer(features, coords)
        return features.transpose(1, 2)
