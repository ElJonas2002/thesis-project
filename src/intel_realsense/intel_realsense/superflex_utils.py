"""
SuperFlex backend: the SuperDec front-end with deformable primitives.

SuperFlex (Tavernini et al., ECCV 2026; third-party checkout in `superflex/`) is SuperDec's
network with a wider head that adds tapering and bending per primitive (see `deformable_sq`).
Preprocessing, normalisation and output frame are SuperDec's, so both backends see the same
4096 points and return primitives in the same camera frame.

The closed-form merge and the LM refinement fit *rigid* superquadrics and would throw the
deformations away, so they are disabled here.
"""
import os
import warnings

import numpy as np
from scipy.spatial import cKDTree
from intel_realsense.superdec_utils import SuperDecRunner
import torch


def _cloud(value, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a nonempty finite (N, 3) cloud in metres')
    return value


def _metric_params(primitives):
    from intel_realsense import deformable_sq as dsq

    shapes = {'scale': (3,), 'shape': (2,), 'rotate': (3, 3), 'trans': (3,),
              'tapering': (2,), 'bending_k': (3,), 'bending_a': (3,)}
    params = {}
    for key in ('scale', 'shape', 'rotate', 'trans') + dsq.DEFORMATION_KEYS:
        if key not in primitives:
            if key in ('scale', 'shape', 'rotate', 'trans'):
                raise ValueError(f'missing primitive parameter {key}')
            continue
        value = torch.as_tensor(primitives[key]).detach().to(device='cpu', dtype=torch.float64)
        if value.ndim != len(shapes[key]) + 1 or tuple(value.shape[1:]) != shapes[key]:
            raise ValueError(f'{key} must have shape (P, {shapes[key]})')
        if not torch.isfinite(value).all():
            raise ValueError(f'{key} contains nonfinite values')
        params[key] = value
    count = len(params['scale'])
    if any(len(value) != count for value in params.values()):
        raise ValueError('primitive parameters must have the same P')
    if (params['scale'] <= 0).any() or (params['shape'] <= 0).any():
        raise ValueError('primitive scales and exponents must be positive')
    if ('bending_k' in params) != ('bending_a' in params):
        raise ValueError('bending_k and bending_a must be provided together')
    return params


def surface_quality_metrics(reference, surface, normalization_scale):
    """Paper metrics on surfaces in metres; F-score at 0.01 in normalized coordinates.

    L1 averages the two mean Euclidean NN distances; L2 averages their squares (not
    their square roots). The scale is the length used to normalize the reference object.
    """
    reference, surface = _cloud(reference, 'reference'), _cloud(surface, 'surface')
    if not np.isfinite(normalization_scale) or normalization_scale <= 0:
        raise ValueError('normalization_scale must be finite and positive')
    completeness = cKDTree(surface).query(reference)[0]
    accuracy = cKDTree(reference).query(surface)[0]
    l1 = float(0.5 * (completeness.mean() + accuracy.mean()))
    l2 = float(0.5 * ((completeness ** 2).mean() + (accuracy ** 2).mean()))
    threshold = 0.01 * normalization_scale
    precision = float((accuracy <= threshold).mean())
    recall = float((completeness <= threshold).mean())
    f_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return dict(chamfer_l1_mm=l1 * 1000, chamfer_l2_mm2=l2 * 1e6,
                chamfer_l1_normalized=l1 / normalization_scale,
                chamfer_l2_normalized=l2 / normalization_scale ** 2,
                f_score_1pct=f_score,
                precision_1pct=precision, recall_1pct=recall,
                cover_mm=float(accuracy.mean() * 1000),
                cover_p95_mm=float(np.percentile(accuracy, 95) * 1000))


def occupancy_iou(params, points, occupancy, chunk_size=4096):
    """IoU of the primitive union on explicit GT occupancy queries, never inferred from depth."""
    from intel_realsense import deformable_sq as dsq

    params = _metric_params(params)
    points = torch.from_numpy(_cloud(points, 'points_iou'))
    labels = torch.as_tensor(occupancy).detach().cpu()
    if labels.shape != (len(points),) or not ((labels == 0) | (labels == 1)).all():
        raise ValueError('occupancy must contain one binary label per query point')
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    intersection = union = 0
    for start in range(0, len(points), chunk_size):
        pred = dsq.inside(points[start:start + chunk_size], params).any(0)
        gt = labels[start:start + chunk_size].bool()
        intersection += int((pred & gt).sum())
        union += int((pred | gt).sum())
    if not union:
        raise ValueError('occupancy IoU is undefined for an empty union')
    return intersection / union


def evaluate_quality(primitives, reference, *, normalization_scale=None, samples=4096,
                     resolution=40, seed=0, points_iou=None, occ_gt=None,
                     reference_kind='visible_surface'):
    """Score active rigid/deformable primitives without changing runner outputs or training.

    Surface samples include all active primitive surfaces, including overlapping/internal
    patches, as in the upstream mesh evaluator. Missing volumetric GT is reported as None.
    Sampling is reproducible and scoring is CPU-only, outside inference latency.
    """
    from intel_realsense import deformable_sq as dsq

    reference = _cloud(reference, 'reference')
    params = _metric_params(primitives)
    if (points_iou is None) != (occ_gt is None):
        raise ValueError('points_iou and occ_gt must be provided together')
    if reference_kind not in ('visible_surface', 'full_surface'):
        raise ValueError('reference_kind must be visible_surface or full_surface')
    if not isinstance(samples, int) or samples <= 0:
        raise ValueError('samples must be a positive integer')
    if not isinstance(resolution, int) or resolution < 2:
        raise ValueError('resolution must be an integer >= 2')
    if normalization_scale is None:
        normalization_scale = 2.0 * np.max(np.abs(reference - reference.mean(0)))
    if not np.isfinite(normalization_scale) or normalization_scale <= 0:
        raise ValueError('normalization_scale must be finite and positive')
    result = dict(n_sq=len(params['scale']), normalization_scale_m=float(normalization_scale),
                  f_threshold_mm=float(10 * normalization_scale), reference_kind=reference_kind,
                  iou=None, iou_status='unavailable_no_occupancy_gt', status='ok')
    if points_iou is not None:
        result.update(iou=occupancy_iou(params, points_iou, occ_gt), iou_status='ok')
    if not result['n_sq']:
        warnings.warn('quality evaluation: empty prediction (no active superquadrics)', UserWarning)
        result.update(status='empty_prediction', radial_mm=None, cover_mm=None, cover_p95_mm=None,
                      chamfer_l1_mm=None, chamfer_l2_mm2=None, chamfer_l1_normalized=None,
                      chamfer_l2_normalized=None, f_score_1pct=0., precision_1pct=0.,
                      recall_1pct=0.)
        return result
    generator = torch.Generator(device='cpu').manual_seed(seed)
    surface, _ = dsq.sample_surface(params, samples, resolution=resolution, generator=generator)
    result.update(surface_quality_metrics(reference, surface, normalization_scale))
    total = 0.
    for chunk in torch.from_numpy(reference).split(4096):
        total += float(dsq.radial_distance(chunk, params).amin(0).sum())
    result['radial_mm'] = total / len(reference) * 1000
    return result


def load_superflex(checkpoint_dir, device):
    """Load a SuperFlex checkpoint folder (`config.yaml` + `ckpt.pt`) in eval mode."""
    from omegaconf import OmegaConf
    from superflex.superflex import SuperFlex

    config = OmegaConf.load(os.path.join(checkpoint_dir, 'config.yaml'))
    # The rigid `base` checkpoint keeps its model section under SuperDec's key.
    model_config = config.get('superflex') or config.get('superdec')
    if model_config is None:
        raise KeyError(f'no superflex or superdec section in {checkpoint_dir}/config.yaml')
    checkpoint = torch.load(os.path.join(checkpoint_dir, 'ckpt.pt'), map_location=device,
                            weights_only=False)
    model = SuperFlex(model_config).to(device)
    # SuperFlex's load_state_dict is strict except for missing deformation heads.
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()


class SuperFlexRunner(SuperDecRunner):
    """
    `SuperDecRunner` with the SuperFlex network.

    Besides SuperDec's keys, each result carries `tapering` (P, 2), dimensionless, and
    `bending_k` (P, 3) in 1/m and `bending_a` (P, 3) in rad, channels in (z, x, y) order; a
    rigid checkpoint (`base`) returns SuperDec's keys only. The deformations live in each
    primitive's own frame, so undoing the canonical rotation leaves them unchanged.
    """

    def __init__(self, superflex_root, checkpoint_dir, merge=False, lm=False, **kwargs):
        for name, requested in (('merge', merge), ('lm', lm)):
            if requested:
                warnings.warn(f'{name} fits rigid superquadrics and would drop the SuperFlex '
                              'deformations; disabled for this backend')
        super().__init__(superflex_root, checkpoint_dir, merge=False, lm=False, **kwargs)

    def load_network(self, checkpoint_dir):
        """Load the SuperFlex checkpoint instead of SuperDec's."""
        return load_superflex(checkpoint_dir, self.device)

    def evaluate_quality(self, primitives, reference, **kwargs):
        """Opt-in quality evaluation of one postprocessed result, in its input frame."""
        return evaluate_quality(primitives, reference, **kwargs)

    def extra_outputs(self, out, b, alive, scale):
        """Deformation parameters of cloud `b`; curvature back from 1/normalised to 1/m."""
        extra = {}
        if 'tapering' in out:
            extra['tapering'] = out['tapering'][b].cpu().numpy()[alive]
        if 'bending_k' in out:
            extra['bending_k'] = out['bending_k'][b].cpu().numpy()[alive] / scale
            extra['bending_a'] = out['bending_a'][b].cpu().numpy()[alive]
        return extra
