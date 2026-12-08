"""
SuperFlex network (Tavernini et al., ECCV 2026): normalised point cloud in, deformable
superquadrics out. Inference only.

Adapted from `superflex/superflex.py` and `superflex/models/{decoder,decoder_layer,heads}.py` of
github.com/GabrielTavernini/superflex @ 15b63b2 (MIT, see LICENSE). Module, parameter and buffer
names are upstream's, so its checkpoints load unchanged. Changes from upstream:

- The heads run on the last decoder layer only. Upstream ran them on every layer and kept the
  last.
- Options that none of the shipped checkpoints use (masked or swapped attention, learnable or no
  positional encoding) are refused rather than carried. Without them, upstream's `DecoderLayer`
  is exactly PyTorch's `nn.TransformerDecoderLayer`, which is used instead.
- A config that omits `masked_attention`, `swapped_attention` or `pos_encoding_type` gets
  upstream's training default (off, off, sinusoidal); upstream raised on the missing key.
- No training-time weight initialisation; weights come from the checkpoint.
- The quaternion is normalised once; upstream normalised it a second time inside `quat2mat`
  (changes the rotation by at most ~1e-16 in float64).
- The positional encoding is built on the CPU (upstream allocated it on 'cuda'), so the model
  builds and loads without a GPU; the checkpoint's buffer overwrites it either way.
- Checkpoints load strictly, through `torch.load(weights_only=True)`, and `load_superflex` freezes
  the parameters (`requires_grad_(False)`).

None of these changes the outputs beyond float rounding. The model is not bit-identical to
upstream on the GPU, for two reasons: frozen parameters make PyTorch's attention take a different
kernel path (about 3e-6 per decoder layer; 0 when upstream is frozen too), and the PVCNN
voxelization sums with atomicAdd in a varying order. With deterministic cuDNN and TF32 off, the
port matches upstream to about 1e-5 (dsqvla/tests/test_superflex_parity.py).
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from dsqvla.decomposition.superflex.point_encoder import StackedPVConv

# Superquadric exponents lie in (SHAPE_MIN, SHAPE_MIN + SHAPE_RANGE).
SHAPE_MIN = 0.1
SHAPE_RANGE = 1.8
# Bending channels come in (z, x, y) order; this picks them from (x, y, z).
ZXY = [2, 0, 1]


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sine/cosine offsets added to the queries (the buffer is also in the checkpoints)."""

    def __init__(self, d_model, length):
        super().__init__()
        position = torch.arange(length, dtype=torch.float).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(length, d_model)
        pe[:, 0::2] = torch.sin(position * frequency)
        pe[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe


class QueryDecoder(nn.Module):
    """Transformer decoder that refines one query per primitive against the point features."""

    def __init__(self, d_model, n_heads, dim_feedforward, n_layers, n_queries):
        super().__init__()
        layer = nn.TransformerDecoderLayer(d_model, n_heads, dim_feedforward, batch_first=True)
        # One layer applied n_layers times: upstream shares its weights, and so do the checkpoints.
        self.layers = nn.ModuleList([layer] * n_layers)
        # One extra query, which never becomes a primitive (see SuperFlex.forward).
        self.positional_encoding = SinusoidalPositionalEncoding(d_model, n_queries + 1)
        self.project_queries = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model))

    def forward(self, queries, point_features):
        """
        `queries` (Q + 1, D) shared by the batch and `point_features` (B, N, D) give the
        refined queries (B, Q + 1, D) and point-to-primitive assignment logits (B, N, Q).
        """
        refined = self.positional_encoding(queries.repeat(point_features.shape[0], 1, 1))
        for layer in self.layers:
            refined = layer(refined, point_features)
        projected = self.project_queries(refined)
        return refined, point_features @ projected.transpose(-1, -2)[..., :-1]


def quaternion_to_matrix(quaternion):
    """Unit quaternions (..., 4) in (w, x, y, z) order -> rotation matrices (..., 3, 3)."""
    w, x, y, z = quaternion.unbind(-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz, xy, xz, yz = w * x, w * y, w * z, x * y, x * z, y * z
    return torch.stack([ww + xx - yy - zz, 2 * xy - 2 * wz, 2 * wy + 2 * xz,
                        2 * wz + 2 * xy, ww - xx + yy - zz, 2 * yz - 2 * wx,
                        2 * xz - 2 * wy, 2 * wx + 2 * yz, ww - xx - yy + zz],
                       dim=-1).unflatten(-1, (3, 3))


def bending_curvature(logits, scale, tapering):
    """
    Bending curvature per channel, in (z, x, y) order and normalised units.

    The bend radius is kept above the primitive's thickness across the bend and above its
    tapered length / pi, so a bent primitive can neither fold onto itself nor close a loop.
    """
    tapered = scale * torch.cat([1 + tapering.abs(), torch.ones_like(scale[..., :1])], dim=-1)
    sx, sy, sz = tapered.unbind(-1)
    thickness = torch.stack(
        [torch.maximum(sy, sz), torch.maximum(sx, sz), torch.maximum(sx, sy)], dim=-1)
    min_radius = torch.maximum(thickness, tapered / torch.pi)[..., ZXY]
    return torch.sigmoid(logits) / min_radius


class SuperFlexHead(nn.Module):
    """Linear heads from each refined query to one superquadric's parameters."""

    def __init__(self, d_model, deformable):
        super().__init__()
        self.deformable = deformable
        self.scale_head = nn.Linear(d_model, 3)
        self.shape_head = nn.Linear(d_model, 2)
        self.rot_head = nn.Linear(d_model, 4)
        self.t_head = nn.Linear(d_model, 3)
        self.exist_head = nn.Linear(d_model, 1)
        if deformable:
            self.tapering_head = nn.Linear(d_model, 2)
            self.bending_k_head = nn.Linear(d_model, 3)
            self.bending_a_head = nn.Linear(d_model, 6)

    def forward(self, queries):
        """
        (B, Q, D) queries -> dict of per-primitive tensors, in normalised units:
        `scale` (B, Q, 3), `shape` (B, Q, 2), `rotate` (B, Q, 3, 3), `trans` (B, Q, 3) and
        `exist` (B, Q, 1) probability; deformable models add `tapering` (B, Q, 2) in (-1, 1),
        `bending_k` (B, Q, 3) and `bending_a` (B, Q, 3) angles in rad, both in (z, x, y) order.
        """
        scale = torch.sigmoid(self.scale_head(queries))
        out = {
            'scale': scale,
            'shape': SHAPE_MIN + SHAPE_RANGE * torch.sigmoid(self.shape_head(queries)),
            'rotate': quaternion_to_matrix(F.normalize(self.rot_head(queries), dim=-1)),
            'trans': self.t_head(queries),
            'exist': torch.sigmoid(self.exist_head(queries)),
        }
        if self.deformable:
            tapering = torch.tanh(self.tapering_head(queries))
            sin_cos = self.bending_a_head(queries).unflatten(-1, (3, 2))
            out.update(tapering=tapering,
                       bending_k=bending_curvature(self.bending_k_head(queries), scale, tapering),
                       bending_a=torch.atan2(sin_cos[..., 0], sin_cos[..., 1]))
        return out


def _check_supported(config):
    decoder = config.decoder
    unsupported = [name for name in ('masked_attention', 'swapped_attention')
                   if decoder.get(name, False)]
    if decoder.get('pos_encoding_type', 'sinusoidal') != 'sinusoidal':
        unsupported.append(f'pos_encoding_type={decoder.pos_encoding_type}')
    if unsupported:
        raise ValueError(f'SuperFlex options not supported by the vendored model: {unsupported}')


class SuperFlex(nn.Module):
    """
    Point cloud (B, N, 3), normalised as in `superflex_utils.normalize_points`, to Q superquadric
    candidates per cloud; `exist` > 0.5 marks the ones in use.

    `config` is a checkpoint's model section (OmegaConf), see `load_superflex`.
    """

    def __init__(self, config):
        super().__init__()
        _check_supported(config)
        decoder = config.decoder
        d_model = config.point_encoder.l3.out_channels
        self.point_encoder = StackedPVConv(config.point_encoder)
        self.layers = QueryDecoder(d_model, decoder.n_heads, decoder.dim_feedforward,
                                   decoder.n_layers, decoder.n_queries)
        self.heads = SuperFlexHead(d_model, deformable=bool(config.get('extended', False)))
        self.register_buffer('init_queries', torch.zeros(decoder.n_queries + 1, d_model))

    def forward(self, points):
        """
        Returns the `SuperFlexHead` outputs plus `assign_matrix` (B, N, Q): each point's
        probabilities over the primitives.
        """
        queries, assignment_logits = self.layers(self.init_queries, self.point_encoder(points))
        # The last query only absorbs attention; it never becomes a primitive.
        out = self.heads(queries[:, :-1])
        out['assign_matrix'] = torch.softmax(assignment_logits, dim=2)
        return out


def load_superflex(checkpoint_dir, device):
    """Load a checkpoint folder (`config.yaml` + `ckpt.pt`) in eval mode, without gradients."""
    checkpoint_dir = Path(checkpoint_dir)
    config = OmegaConf.load(checkpoint_dir / 'config.yaml')
    # The rigid `base` checkpoint keeps its model section under SuperDec's key.
    model_config = config.get('superflex') or config.get('superdec')
    if model_config is None:
        raise KeyError(f'no superflex or superdec section in {checkpoint_dir / "config.yaml"}')
    checkpoint = torch.load(checkpoint_dir / 'ckpt.pt', map_location='cpu', weights_only=True)
    model = SuperFlex(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval().requires_grad_(False)
