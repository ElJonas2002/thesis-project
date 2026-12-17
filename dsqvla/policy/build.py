"""Build the policy and the superquadric feature scaling from `config.yaml`."""
from pathlib import Path

from omegaconf import OmegaConf

from dsqvla.policy.action_expert import ActionExpert
from dsqvla.policy.diffusion_policy import DiffusionPolicy
from dsqvla.policy.obs_encoder import load_dinov2, ObsEncoder
from dsqvla.policy.sq_features import FeatureScaling
from dsqvla.policy.sq_injector import SQInjector

CONFIG_PATH = Path(__file__).with_name('config.yaml')


def load_config(overrides=()):
    """The default configuration with `overrides` such as 'injector.n_blocks=2' applied."""
    config = OmegaConf.load(CONFIG_PATH)
    OmegaConf.set_struct(config, True)  # a misspelt override raises instead of being ignored
    config.merge_with_dotlist(list(overrides))
    return config


def build_policy(config, load_backbone=load_dinov2):
    """A `DiffusionPolicy` with untrained weights and pretrained image backbones."""
    cameras = config.obs_encoder
    encoder = ObsEncoder(
        load_backbone(cameras.fixed_backbone),
        load_backbone(cameras.wrist_backbone) if cameras.use_wrist_camera else None,
        state_dim=cameras.state_dim, image_size=cameras.image_size, width=config.expert.width)
    expert = ActionExpert(n_cond_tokens=encoder.n_tokens, **config.expert)
    injector = None
    if config.injector.n_blocks != 0:
        injector = SQInjector(expert.width, config.expert.depth, **config.injector)
    return DiffusionPolicy(encoder, expert, injector, **config.diffusion)


def build_feature_scaling(config):
    return FeatureScaling(**OmegaConf.to_container(config.feature_scaling))
