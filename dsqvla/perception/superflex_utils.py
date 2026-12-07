"""
SuperFlex front-end: preprocessing, inference and quality metrics.

SuperFlex (Tavernini et al., ECCV 2026; third-party checkout in `superflex/`) predicts
superquadrics with tapering and bending per primitive (see `deformable_sq`). ROS-free copy of
`src/intel_realsense/intel_realsense/superflex_utils.py`; keep both in sync.
"""
import os
import sys
import time
import warnings

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
import torch

from dsqvla.perception import deformable_sq as dsq

# Number of points to sample for the network.
# More or less points will be randomly sampled from the input point cloud.
N_POINTS = 4096

# Checkpoint used when none is given, relative to the `superflex/` checkout.
DEFAULT_CHECKPOINT = os.path.join('checkpoints', 'robust')


def add_superflex_to_path(root):
    """
    The repo folder `superflex/` shadows the package of the same name, so its parent wins.
    """
    root = os.path.abspath(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def canonical_rotation(normal):
    """
    Rotation taking the table normal to +Y, matching the ShapeNet y-up training convention.
    """
    up = normal / np.linalg.norm(normal)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(up @ ref) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up, ref)
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, up)
    return np.stack([x_axis, up, z_axis])


def complete_shell(points, normal, offset, rng, grid=64, floor_ratio=0.3, wall_ratio=0.6):
    """
    Close the single-view shell using the table as a floor.

    The network was trained on points sampled from *closed mesh surfaces*, not a filled solid: the visible surface, 
    the footprint acting as the bottom face, and vertical walls raised along the silhouette to stand in for the
    occluded sides. Wall heights and cell positions are drawn continuously; sampling them on
    a fixed ladder makes the network fit one flat primitive per rung.
    """
    # 1. Get the up (y) and plane axes (x, z) for the floor plane.
    up = normal / np.linalg.norm(normal)
    plane_axes = canonical_rotation(normal)[[0, 2]]

    # 2. Compute the height of each point above the floor and its UV coordinates in the plane (projection onto the floor).
    height = np.maximum(points @ up + offset, 0.0)
    uv = points @ plane_axes.T

    # 3. Create a grid x grid mesh covering the UV plane of the points.
    lo = uv.min(axis=0)
    span = np.maximum(uv.max(axis=0) - lo, 1e-6)
    cell = np.clip(((uv - lo) / span * (grid - 1)).astype(np.int32), 0, grid - 1)

    # 4. Compute a height map: maximum height of each cell
    hmap = np.zeros((grid, grid), np.float32)
    np.maximum.at(hmap, (cell[:, 1], cell[:, 0]), height.astype(np.float32))

    # 5. Use ellipse kernel to avoid squaring off round silhouettes.
    round3 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    occupied = cv.morphologyEx((hmap > 0).astype(np.uint8), cv.MORPH_CLOSE, round3)
    hmap = cv.dilate(hmap, round3)

    def to_3d(rows, cols, heights):
        """
        Convert 2D grid coordinates and heights back to 3D points with a small jitter inside each cell 
        so that the raster grid does not show up as stair steps.
        Args:
            rows (np.ndarray): Row indices of the occupied cells.
            cols (np.ndarray): Column indices of the occupied cells.
            heights (np.ndarray): Heights corresponding to each cell.

        Returns:
            np.ndarray: 3D points reconstructed from the 2D grid and heights.
        """
        jitter = rng.uniform(-0.5, 0.5, (rows.shape[0], 2))
        centres = (np.stack([cols, rows], axis=1) + jitter) / (grid - 1) * span + lo
        return centres @ plane_axes + np.outer(heights - offset, up)

    # 6. Sample points from the occupied floor and wall cells to reconstruct the 3D scene.s
    rows, cols = np.nonzero(occupied)
    if rows.size == 0:
        return points
    pick = rng.integers(0, rows.shape[0], int(points.shape[0] * floor_ratio))
    floor = to_3d(rows[pick], cols[pick], np.zeros(pick.shape[0]))

    border = occupied - cv.erode(occupied, round3)
    brows, bcols = np.nonzero(border)
    if brows.size == 0:
        return np.vstack([points, floor])
    pick = rng.integers(0, brows.shape[0], int(points.shape[0] * wall_ratio))
    tops = hmap[brows[pick], bcols[pick]] * rng.random(pick.shape[0])
    walls = to_3d(brows[pick], bcols[pick], tops)

    return np.vstack([points, floor, walls])


def uniform_resample(points, target=N_POINTS):
    """
    Equalise surface density before inference.

    ShapeNet clouds are sampled uniformly over a mesh, but a depth camera puts far more
    points on the face it can see than the synthetic floor/walls carry. The assignment
    matrix allocates primitives roughly in proportion to point density, so the visible
    face ends up wearing several stacked slabs.
    """
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    diag = np.linalg.norm(points.max(axis=0) - points.min(axis=0))

    low, high = diag / 400.0, diag / 8.0
    best = points
    for _ in range(20):
        voxel = 0.5 * (low + high)
        down = np.asarray(pc.voxel_down_sample(voxel).points)
        if down.shape[0] >= target:
            best = down
            low = voxel
        else:
            high = voxel
        if abs(down.shape[0] - 1.3 * target) < 0.05 * target:
            break
    return best


def denoise(points, neighbours=20, std_ratio=2.0):
    """
    Statistical outlier removal; a single flying pixel corrupts the whole normalisation.
    """
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    kept, _ = pc.remove_statistical_outlier(nb_neighbors=neighbours, std_ratio=std_ratio)
    kept = np.asarray(kept.points)
    return kept if kept.shape[0] >= 32 else points


def normalize_points(points):
    """
    Normalize points to fit within a unit cube centered at the origin.
    """
    translation = points.mean(0)
    points = points - translation
    scale = 2.0 * np.max(np.abs(points))
    return points / scale, translation, scale


def _cloud(value, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a nonempty finite (N, 3) cloud in metres')
    return value


def _metric_params(primitives):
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


class StageClock:
    """Wall time per pipeline stage; with `sync`, queued CUDA work is waited for at every lap."""

    def __init__(self, sync):
        self.sync = sync
        self.laps = {}
        self.start = self.last = self._now()

    def _now(self):
        if self.sync:
            torch.cuda.synchronize()
        return time.perf_counter()

    def lap(self, stage):
        now = self._now()
        self.laps[stage] = now - self.last
        self.last = now

    def total(self):
        self.laps['total'] = self.last - self.start
        return self.laps


class SuperFlexRunner:
    """
    Point clouds in, superquadrics out, in the frame the clouds arrived in.

    Defaults: denoise + complete + canonical + uniform. Each result carries `scale`, `shape`,
    `rotate` and `trans`, plus `tapering` (P, 2), dimensionless, and `bending_k` (P, 3) in 1/m
    and `bending_a` (P, 3) in rad, channels in (z, x, y) order; a rigid checkpoint (`base`)
    returns the first four only. The deformations live in each primitive's own frame, so
    undoing the canonical rotation leaves them unchanged.

    A call runs `prepare_batch`, the network and `postprocess`, and leaves the wall time of
    each stage in `last_timings` (seconds). Only with `profile` are the stages synchronised
    with CUDA, so that GPU time is charged to the right stage; the live loop leaves it off to avoid
    the stalls. `model` replaces the network, for tests.
    """

    def __init__(self, superflex_root, checkpoint_dir, device=None, denoise=True,
                 complete=True, canonical=True, uniform=True, seed=0, profile=False, model=None):
        if superflex_root is not None:
            add_superflex_to_path(superflex_root)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = load_superflex(checkpoint_dir, self.device) if model is None else model
        self.denoise = denoise
        self.complete = complete
        self.canonical = canonical
        self.uniform = uniform
        self.rng = np.random.default_rng(seed)
        self.profile = profile
        self.last_timings = None

    def prepare(self, points, plane, frame):
        if self.denoise:
            points = denoise(points)
        if self.complete and plane is not None:
            points = complete_shell(points, plane[0], plane[1], self.rng)
        if frame is not None:
            points = points @ frame.T
        if self.uniform:
            points = uniform_resample(points)
        idx = self.rng.choice(points.shape[0], N_POINTS, replace=points.shape[0] < N_POINTS)
        return points[idx]

    def prepare_batch(self, clouds, plane):
        """Preprocess and normalise every cloud into one (B, N_POINTS, 3) batch."""
        frame = canonical_rotation(plane[0]) if (self.canonical and plane is not None) else None

        batch, shifts, scales = [], [], []
        for points in clouds:
            normalized, shift, scale = normalize_points(self.prepare(points, plane, frame))
            batch.append(normalized)
            shifts.append(shift)
            scales.append(scale)

        x = torch.from_numpy(np.stack(batch)).float().to(self.device)
        return x, shifts, scales, frame

    @torch.no_grad()
    def __call__(self, clouds, plane=None):
        """`clouds` is a list of (N, 3) arrays; returns one dict of primitives per cloud."""
        clock = StageClock(self.profile and torch.device(self.device).type == 'cuda')
        x, shifts, scales, frame = self.prepare_batch(clouds, plane)
        clock.lap('prepare')

        out = self.model(x)
        out = {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}
        clock.lap('network')

        results = self.postprocess(out, shifts, scales, frame)
        clock.lap('postprocess')
        self.last_timings = clock.total()
        return results

    def postprocess(self, out, shifts, scales, frame):
        """Keep each cloud's alive primitives, undoing the normalisation and canonical frame."""
        scale = np.asarray(scales)[:, None]
        results = []
        for b in range(len(scales)):
            alive = out['exist'][b, :, 0].cpu().numpy() > 0.5
            sizes = out['scale'][b].cpu().numpy()[alive] * scale[b]
            trans = out['trans'][b].cpu().numpy()[alive] * scale[b] + shifts[b]
            rotate = out['rotate'][b].cpu().numpy()[alive]
            if frame is not None:
                # Undo the canonical rotation so the primitives land back in the camera frame.
                trans = trans @ frame
                rotate = np.einsum('ij,pjk->pik', frame.T, rotate)
            result = {'scale': sizes, 'shape': out['shape'][b].cpu().numpy()[alive],
                      'rotate': rotate, 'trans': trans}
            if 'tapering' in out:
                result['tapering'] = out['tapering'][b].cpu().numpy()[alive]
            if 'bending_k' in out:
                # Curvature back from 1/normalised to 1/m.
                result['bending_k'] = out['bending_k'][b].cpu().numpy()[alive] / scales[b]
                result['bending_a'] = out['bending_a'][b].cpu().numpy()[alive]
            results.append(result)
        return results

    def evaluate_quality(self, primitives, reference, **kwargs):
        """Opt-in quality evaluation of one postprocessed result, in its input frame."""
        return evaluate_quality(primitives, reference, **kwargs)


def make_runner(repo_root='.', checkpoint_dir='', **kwargs):
    """
    Build a `SuperFlexRunner` on the `<repo_root>/superflex/` checkout.

    An empty `checkpoint_dir` picks DEFAULT_CHECKPOINT there. Other keyword arguments go to
    the runner.
    """
    root = os.path.abspath(os.path.join(repo_root, 'superflex'))
    checkpoint_dir = checkpoint_dir or os.path.join(root, DEFAULT_CHECKPOINT)
    return SuperFlexRunner(root, checkpoint_dir, **kwargs)
