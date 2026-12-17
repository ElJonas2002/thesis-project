"""
Observation encoder: camera images, target mask and robot state to condition tokens.

Follows the observation design of the DexGraspVLA controller (arXiv 2502.20900): frozen DINOv2
patch features, a small trained transformer for the target mask, and a projection per input. It
is an independent implementation, and differs in three ways: the wrist camera is optional, the
token width and the state size are settings, and images are RGB.

The thesis policy uses the fixed camera only. The wrist camera is for an ablation study; that
policy needs its own training, since the expert learns from the tokens it is given.
"""
import torch
from torch import nn
from torchvision import transforms

PATCH_SIZE = 14
DINOV2_REPO = 'facebookresearch/dinov2'
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_dinov2(name):
    """Pretrained DINOv2 from torch.hub (downloaded on first use), e.g. 'dinov2_vitb14'."""
    return torch.hub.load(DINOV2_REPO, name, trust_repo=True)


def _projection(in_features, hidden, width):
    return nn.Sequential(nn.Linear(in_features, hidden), nn.LayerNorm(hidden), nn.GELU(),
                         nn.Dropout(0.1), nn.Linear(hidden, width), nn.LayerNorm(width))


class FrozenBackbone(nn.Module):
    """RGB images in [0, 1] to DINOv2 patch features, without gradients."""

    def __init__(self, dinov2):
        super().__init__()
        self.dinov2 = dinov2.requires_grad_(False).eval()
        self.features = dinov2.embed_dim
        self.jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
        self.normalise = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def train(self, mode=True):
        super().train(mode)
        self.dinov2.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        if self.training:
            images = self.jitter(images)
        return self.dinov2.get_intermediate_layers(self.normalise(images), n=1)[0]


class MaskEncoder(nn.Module):
    """Binary target mask (B, 1, H, W) to one feature vector per image patch."""

    def __init__(self, features, n_layers=4, n_heads=8):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, features, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.norm = nn.LayerNorm(features)
        layer = nn.TransformerEncoderLayer(features, n_heads, 4 * features, dropout=0.0,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, mask):
        return self.transformer(self.norm(self.patch_embed(mask).flatten(2).transpose(1, 2)))


class ObsEncoder(nn.Module):
    """
    Observation dict to condition tokens (B, n_tokens, width).

    - `fixed_rgb` (B, 3, S, S): fixed camera, RGB in [0, 1], S = `image_size`.
    - `target_mask` (B, 1, S, S): 1 on the target object in the fixed image.
    - `state` (B, state_dim): robot state.
    - `wrist_rgb` (B, 3, S, S): wrist camera; required with `wrist_backbone`, refused without it.

    Pass a `wrist_backbone` to use both cameras, or None for the fixed camera alone.
    """

    def __init__(self, fixed_backbone, wrist_backbone=None, *, state_dim, image_size=518,
                 width=1024):
        super().__init__()
        if image_size % PATCH_SIZE:
            raise ValueError(f'image_size must be a multiple of {PATCH_SIZE}, got {image_size}')
        features = fixed_backbone.embed_dim
        self.fixed_backbone = FrozenBackbone(fixed_backbone)
        self.mask_encoder = MaskEncoder(features)
        self.fixed_proj = _projection(2 * features, width, width)
        self.state_proj = _projection(state_dim, 256, width)
        self.input_shapes = {'fixed_rgb': (3, image_size, image_size),
                             'target_mask': (1, image_size, image_size), 'state': (state_dim,)}
        self.n_tokens = (image_size // PATCH_SIZE) ** 2 + 1
        self.use_wrist_camera = wrist_backbone is not None
        if self.use_wrist_camera:
            self.wrist_backbone = FrozenBackbone(wrist_backbone)
            self.wrist_proj = _projection(wrist_backbone.embed_dim, width, width)
            self.input_shapes['wrist_rgb'] = (3, image_size, image_size)
            self.n_tokens += (image_size // PATCH_SIZE) ** 2

    def forward(self, obs):
        self._check(obs)
        fixed = torch.cat([self.fixed_backbone(obs['fixed_rgb']),
                           self.mask_encoder(obs['target_mask'])], dim=-1)
        tokens = [self.fixed_proj(fixed)]
        if self.use_wrist_camera:
            tokens.append(self.wrist_proj(self.wrist_backbone(obs['wrist_rgb'])))
        tokens.append(self.state_proj(obs['state'])[:, None])
        return torch.cat(tokens, dim=1)

    def _check(self, obs):
        if 'wrist_rgb' in obs and not self.use_wrist_camera:
            raise ValueError('got wrist_rgb, but this policy uses the fixed camera only')
        for name, shape in self.input_shapes.items():
            if name not in obs:
                raise ValueError(f'observation {name!r} is missing')
            if tuple(obs[name].shape[1:]) != shape:
                raise ValueError(f'observation {name!r} must be (B, {", ".join(map(str, shape))}), '
                                 f'got {tuple(obs[name].shape)}')
