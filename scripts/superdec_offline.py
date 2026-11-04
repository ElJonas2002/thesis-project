"""
Offline sanity check for SuperDec / SuperFlex on point clouds captured by the fastsam_node
snapshot service.

Capture a scene with:

    ros2 service call /fastsam_node/snapshot std_srvs/srv/Trigger

which writes snapshots/<timestamp>/objNN.ply plus plane.npz. This script then runs the chosen
backend over every object of a snapshot and reports how many superquadrics survive, how big
they are, and how well they cover the input. The preprocessing switches (--canonical,
--complete, --uniform, --denoise) exist to measure what each one is worth before any of it
gets baked into a ROS node. Without a display, --export writes the fitted meshes and the
segmented clouds as PLY files to open elsewhere.

--backend superdec (default, `normalized` checkpoint) gives rigid primitives that --merge and
--lm can refine. --backend superflex (`robust` checkpoint) adds tapering and bending per
primitive; merge and LM fit rigid superquadrics and would drop them, so they are ignored.

    python scripts/superdec_offline.py --canonical --denoise --export exports/run01
    python scripts/superdec_offline.py --backend superflex --canonical --denoise --complete \
        --uniform
"""
import argparse
import glob
import importlib
import json
import os
import re
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src', 'intel_realsense'))

from intel_realsense import deformable_sq  # noqa: E402
from intel_realsense.superflex_utils import evaluate_quality  # noqa: E402
from intel_realsense.superdec_utils import (  # noqa: E402
    add_superdec_to_path, BACKENDS, canonical_rotation, complete_shell, DEFAULT_CHECKPOINTS,
    denoise, lm_stage, load_model, merge_stage, N_POINTS, normalize_points, table_up,
    uniform_resample)


def read_ply(path):
    """Read the binary xyz PLY written by fastsam_node."""
    with open(path, 'rb') as f:
        header = b''
        while True:
            line = f.readline()
            header += line
            if line.strip() == b'end_header' or not line:
                break
        count = int(re.search(rb'element vertex (\d+)', header).group(1))
        data = np.frombuffer(f.read(count * 12), dtype='<f4')
    return data.reshape(count, 3).astype(np.float64)


def resolve_snapshot(path):
    """
    Accept either a capture folder or the parent, in which case the newest capture wins.
    """
    if glob.glob(os.path.join(path, 'obj*.ply')):
        return path
    # Capture folders are named after their timestamp, so sorting by name sorts by time.
    captures = [d for d in sorted(glob.glob(os.path.join(path, '*')))
                if glob.glob(os.path.join(d, 'obj*.ply'))]
    if not captures:
        raise SystemExit(f'No obj*.ply found in {path} or any of its subfolders')
    return captures[-1]


def load_backend(backend, checkpoint_dir, device):
    """
    Network and the upstream PredictionHandler class of `backend`.

    The upstream repo is put on sys.path here, not at import time, so that only the selected
    backend's package is imported.
    """
    root = add_superdec_to_path(os.path.join(REPO_ROOT, backend))
    checkpoint_dir = (os.path.join(REPO_ROOT, checkpoint_dir) if checkpoint_dir
                      else os.path.join(root, DEFAULT_CHECKPOINTS[backend]))
    if backend == 'superflex':
        from intel_realsense.superflex_utils import load_superflex
        model = load_superflex(checkpoint_dir, device)
    else:
        model = load_model(checkpoint_dir, device)
    handler = importlib.import_module(f'{backend}.utils.predictions_handler').PredictionHandler
    return model, handler, checkpoint_dir


def denormalize(out, translations, scales):
    """
    Undo `normalize_points` on the network output: (B,) scales, (B, 3) translations.

    Same maths as the upstream `denormalize_outdict` (z_up=False), done here because SuperFlex's
    dataloader module imports training-only dependencies (torch_geometric). Curvature is
    1/length, so `bending_k` is divided by the scale.
    """
    scale = torch.as_tensor(scales, dtype=out['scale'].dtype)[:, None, None]
    shift = torch.as_tensor(translations, dtype=out['trans'].dtype)[:, None, :]
    out = dict(out)
    out['scale'] = out['scale'] * scale
    out['trans'] = out['trans'] * scale + shift
    if 'bending_k' in out:
        out['bending_k'] = out['bending_k'] / scale
    return out


def preprocess(path, plane, args, rng):
    points = read_ply(path)
    raw_count = points.shape[0]

    if args.denoise:
        points = denoise(points)
    if args.complete and plane is not None:
        points = complete_shell(points, *plane, rng)
    if args.canonical and plane is not None:
        points = points @ canonical_rotation(plane[0]).T
    if args.uniform:
        points = uniform_resample(points)

    idx = rng.choice(points.shape[0], N_POINTS, replace=points.shape[0] < N_POINTS)
    return points[idx], raw_count, points.shape[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', default='snapshots')
    parser.add_argument('--backend', choices=BACKENDS, default='superdec',
                        help='network: superdec (rigid) or superflex (tapered and bent)')
    parser.add_argument('--checkpoint-dir', default='',
                        help='checkpoint folder relative to the repo root; empty picks the '
                             'backend default (superdec/checkpoints/normalized, '
                             'superflex/checkpoints/robust)')
    parser.add_argument('--canonical', action='store_true', help='rotate so the table normal is +Y')
    parser.add_argument('--complete', action='store_true',
                        help='close the shell: footprint as floor + silhouette walls')
    parser.add_argument('--uniform', action='store_true',
                        help='voxel downsample so surface density is uniform')
    parser.add_argument('--denoise', action='store_true', help='statistical outlier removal')
    parser.add_argument('--lm', action='store_true',
                        help='Levenberg-Marquardt refinement after the merge, kept per primitive '
                             'only if it lowers the radial error (CUDA only, superdec only)')
    parser.add_argument('--lm-steps', type=int, default=5, help='LM iterations')
    parser.add_argument('--merge', action='store_true',
                        help='greedily merge primitives a single superquadric can explain '
                             '(superdec only)')
    parser.add_argument('--merge-tol', type=float, default=1.3,
                        help='accept a merge while its fit and coverage errors stay under '
                             'tol x those of the primitives it replaces')
    parser.add_argument('--merge-grid', type=int, default=5, help='exponent grid used in the search')
    parser.add_argument('--merge-cap', type=int, default=192, help='points per group during the search')
    parser.add_argument('--merge-trim', type=float, default=0.01,
                        help='fraction of points ignored per side when fitting a merged primitive')
    parser.add_argument('--merge-adjacency', type=float, default=0.05,
                        help='max gap between primitives that may merge (normalised units)')
    parser.add_argument('--json', help='write the per-object metrics to this JSON file')
    parser.add_argument('--metric-samples', type=int, default=4096)
    parser.add_argument('--metric-resolution', type=int, default=40)
    parser.add_argument('--warmup', type=int, default=2, help='untimed network calls')
    parser.add_argument('--reference-dir',
                        help='optional full GT: objNN.npz with pointcloud (metres in input '
                             'frame), points_iou (M,3), occ (M,) binary occupancy labels')
    parser.add_argument('--resolution', type=int, default=20)
    parser.add_argument('--export', help='write the fitted meshes and segmented clouds as PLY here')
    parser.add_argument('--viser', action='store_true')
    args = parser.parse_args()
    if args.metric_samples <= 0 or args.metric_resolution < 2 or args.warmup < 0:
        parser.error('metric samples must be positive, resolution >= 2 and warmup >= 0')

    snapshot_dir = resolve_snapshot(os.path.join(REPO_ROOT, args.snapshot))
    ply_files = sorted(glob.glob(os.path.join(snapshot_dir, 'obj*.ply')))
    if not ply_files:
        raise SystemExit(f'No obj*.ply found in {snapshot_dir}')
    print(f'Snapshot: {snapshot_dir}')

    plane = None
    plane_file = os.path.join(snapshot_dir, 'plane.npz')
    if os.path.exists(plane_file):
        data = np.load(plane_file)
        plane = (data['normal'], float(data['offset']))
        print(f'Plane: normal={plane[0].round(3)} offset={plane[1]:.3f}')
    elif args.canonical:
        raise SystemExit(f'--canonical needs a plane.npz in {snapshot_dir}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, PredictionHandler, checkpoint_dir = load_backend(args.backend, args.checkpoint_dir,
                                                            device)
    print(f'Backend: {args.backend} ({checkpoint_dir})')
    if args.backend == 'superflex':
        for flag in ('merge', 'lm'):
            if getattr(args, flag):
                print(f'--{flag} fits rigid superquadrics and would drop the SuperFlex '
                      'deformations; ignored')
                setattr(args, flag, False)
    if args.lm and device != 'cuda':
        print('LM refinement needs CUDA; --lm ignored')
        args.lm = False

    rng = np.random.default_rng(0)
    batch, translations, scales, names = [], [], [], []
    for path in ply_files:
        points, raw_count, used_count = preprocess(path, plane, args, rng)
        normalized, translation, scale = normalize_points(points)
        batch.append(normalized)
        translations.append(translation)
        scales.append(scale)
        names.append(os.path.basename(path))
        print(f'{names[-1]:>28s}  raw={raw_count:6d}  after_prep={used_count:6d}  extent={scale:.3f} m')

    x = torch.from_numpy(np.stack(batch)).float().to(device)
    with torch.no_grad():
        for _ in range(args.warmup):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        network_time = time.perf_counter() - start
    out = {k: v.to(device) for k, v in out.items() if isinstance(v, torch.Tensor)}

    raw_count = (out['exist'][..., 0] > 0.5).sum(1).tolist()
    merge_time = None
    if args.merge:
        frame = canonical_rotation(plane[0]) if (args.canonical and plane is not None) else None
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            # Same seeding as SuperDecRunner: a fresh generator, so the merge is reproducible.
            out = merge_stage(x, out, np.random.default_rng(0), args.merge_tol, args.merge_grid,
                              args.merge_cap, table_up(plane, frame), args.merge_trim,
                              args.merge_adjacency)
        if device == 'cuda':
            torch.cuda.synchronize()
        merge_time = time.perf_counter() - start
        print(f'\nmerge: {merge_time:.2f} s for {x.shape[0]} objects')

    unassigned = unassigned_fraction(out)
    errors = object_errors(x, out)
    lm_errors = None
    if args.lm:
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            out, stats = lm_stage(x, out, args.lm_steps)
        torch.cuda.synchronize()
        print(f'lm: {time.perf_counter() - start:.2f} s, accepted {stats["accepted"]}/'
              f'{stats["alive"]} primitives')
        lm_errors = object_errors(x, out)
    out = {k: v.detach().cpu() for k, v in out.items()}

    translations, scales = np.stack(translations), np.array(scales)
    out = denormalize(out, translations, scales)
    pcs = x.cpu() * torch.as_tensor(scales, dtype=x.dtype)[:, None, None] \
        + torch.as_tensor(translations, dtype=x.dtype)[:, None, :]

    handler = PredictionHandler.from_outdict(dict(out), pcs, names)
    report(handler, names, out)

    if lm_errors is None:
        print(f'\n{"object":>28s}  {"recon error":>13s}')
        for name, error, scale in zip(names, errors, scales):
            print(f'{name:>28s}  {error * scale * 1000:10.2f} mm')
    else:
        print(f'\n{"object":>28s}  {"before LM":>13s}  {"after LM":>13s}')
        for name, error, lm_error, scale in zip(names, errors, lm_errors, scales):
            print(f'{name:>28s}  {error * scale * 1000:10.2f} mm  {lm_error * scale * 1000:10.2f} mm')

    quality = []
    for i, path in enumerate(ply_files):
        alive = out['exist'][i, :, 0] > 0.5
        keys = ('scale', 'shape', 'rotate', 'trans') + deformable_sq.DEFORMATION_KEYS
        params = {k: out[k][i][alive] for k in keys if k in out}
        reference, queries, occupancy = read_ply(path), None, None
        reference_kind = 'visible_surface'
        if args.reference_dir:
            reference_file = os.path.join(REPO_ROOT, args.reference_dir,
                                          os.path.splitext(names[i])[0] + '.npz')
            with np.load(reference_file) as data:
                reference = data['pointcloud']
                queries, occupancy = data['points_iou'], data['occ']
            reference_kind = 'full_surface'
        if args.canonical and plane is not None:
            frame = canonical_rotation(plane[0])
            reference = reference @ frame.T
            if queries is not None:
                queries = queries @ frame.T
        quality.append(evaluate_quality(
            params, reference, samples=args.metric_samples, resolution=args.metric_resolution,
            points_iou=queries, occ_gt=occupancy, reference_kind=reference_kind))
    coverage = [(q['cover_mm'], q['cover_p95_mm']) for q in quality]
    print(f'\n{"object":>28s}  {"#sq net":>7s}  {"L1 mm":>9s}  {"L2 mm2":>9s}  '
          f'{"F@1%":>8s}  {"IoU":>8s}  {"unassigned":>10s}')
    final_errors = errors if lm_errors is None else lm_errors
    for i, name in enumerate(names):
        q = quality[i]
        l1 = f'{q["chamfer_l1_mm"]:.2f}' if q['chamfer_l1_mm'] is not None else 'N/A'
        l2 = f'{q["chamfer_l2_mm2"]:.2f}' if q['chamfer_l2_mm2'] is not None else 'N/A'
        iou = f'{q["iou"]:.3f}' if q['iou'] is not None else 'N/A'
        print(f'{name:>28s}  {raw_count[i]:7d}  {l1:>9s}  {l2:>9s}  '
              f'{q["f_score_1pct"]:8.3f}  {iou:>8s}  {100 * unassigned[i]:9.1f}%')
    print(f'\nnetwork: {network_time * 1000:.2f} ms/batch, '
          f'{network_time * 1000 / len(names):.2f} ms/object (excludes preparation and scoring)')
    print('Chamfer uses Euclidean surface NN distances in both directions, not radial error.')
    if not args.reference_dir:
        print('Reference: raw visible depth, not shell completion. IoU unavailable without '
              'full-object occupancy GT; these are not full-shape paper benchmark scores.')

    if args.json:
        alive = handler.exist[:, :, 0] > 0.5
        rows = [{'object': name, 'sq_net': int(raw_count[i]), 'sq': int(alive[i].sum()),
                 'recon_mm': (final_errors[i] * scales[i] * 1000
                              if np.isfinite(final_errors[i]) else None), 'cover_mm': coverage[i][0],
                 'cover_p95_mm': coverage[i][1], 'unassigned': unassigned[i],
                 'eps': (handler.exponents[i][alive[i]].mean(axis=0).tolist()
                         if alive[i].any() else None),
                 'volume': float(np.prod(handler.scale[i][alive[i]] * 2.0, axis=1).sum())}
                for i, name in enumerate(names)]
        if deformable_sq.has_deformation(out):
            for i, row in enumerate(rows):
                taper, bend = deformation_extremes(out, i, alive[i])
                row.update(taper_max=taper, bending_k_max_per_m=bend)
        for row, q in zip(rows, quality):
            row.update(q)
            row['network_ms_per_object'] = network_time * 1000 / len(names)
        with open(args.json, 'w') as f:
            json.dump({'snapshot': snapshot_dir, 'backend': args.backend,
                       'checkpoint': checkpoint_dir, 'args': vars(args), 'merge_s': merge_time,
                       'network_s': network_time, 'metric_seed': 0,
                       'objects': rows}, f, indent=1, allow_nan=False)

    if args.export:
        export(handler, names, os.path.join(REPO_ROOT, args.export), args.resolution)

    if args.viser:
        show(handler, args.resolution)


def unassigned_fraction(out):
    """Share of points whose primitive is switched off, or that have no primitive at all."""
    assign = out['assign_matrix']
    alive = out['exist'][..., 0] > 0.5
    owner = alive.gather(1, assign.argmax(-1)) & (assign.sum(-1) > 0)
    return (1.0 - owner.float().mean(1)).tolist()


def object_errors(x, out):
    """
    Mean radial distance from each object's points to its closest alive primitive.

    Uses `deformable_sq`, which matches SuperFlex's training loss and reduces exactly to the
    rigid Solina-Bajcsy distance when the deformation keys are absent (SuperDec).
    """
    keys = ('scale', 'shape', 'rotate', 'trans') + deformable_sq.DEFORMATION_KEYS
    errors = []
    for b in range(x.shape[0]):
        alive = out['exist'][b, :, 0] > 0.5
        if not alive.any():
            errors.append(float('nan'))
            continue
        params = {k: out[k][b][alive] for k in keys if k in out}
        distance = deformable_sq.radial_distance(x[b], params)
        errors.append(float(distance.amin(dim=0).mean()))
    return errors


def report(handler, names, out):
    """Per-object primitive statistics; deformation columns only when the backend has them."""
    deformed = deformable_sq.has_deformation(out)
    header = (f'\n{"object":>28s}  {"#sq":>4s}  {"min edge":>9s}  {"max edge":>9s}  '
              f'{"flatness":>9s}  {"eps_prof":>9s}  {"eps_sect":>9s}  {"volume":>9s}')
    if deformed:
        header += f'  {"|taper|max":>10s}  {"|k|max 1/m":>10s}'
    print(header)
    for i, name in enumerate(names):
        alive = handler.exist[i, :, 0] > 0.5
        if not alive.any():
            print(f'{name:>28s}  {0:4d}')
            continue
        sizes = handler.scale[i][alive] * 2.0
        # A slab patching the visible surface has one edge far shorter than the others.
        flatness = (sizes.min(axis=1) / sizes.max(axis=1)).mean()
        eps = handler.exponents[i][alive].mean(axis=0)
        volume = np.prod(sizes, axis=1).sum()
        row = (f'{name:>28s}  {alive.sum():4d}  {sizes.min():9.4f}  {sizes.max():9.4f}  '
               f'{flatness:9.3f}  {eps[0]:9.3f}  {eps[1]:9.3f}  {volume:9.5f}')
        if deformed:
            taper, bend = deformation_extremes(out, i, alive)
            row += f'  {taper:10.3f}  {bend:10.2f}'
        print(row)
    print('\nflatness = mean(min edge / max edge). <0.15 means flat patches glued to the')
    print('visible surface; >0.35 means the primitives actually have volume.')
    print('eps_prof / eps_sect = superquadric exponents. ~0.1 is a sharp box edge, ~1.0 is')
    print('round. A cylinder wants eps_prof~0.1 with eps_sect~1.0; a cube wants both ~0.1.')
    if deformed:
        print('|taper|max / |k|max = largest tapering (dimensionless, in [-1, 1]) and bending')
        print('curvature (1/m) over the alive primitives; 0 means a rigid superquadric.')


def deformation_extremes(out, b, alive):
    """Largest |tapering| and |bending curvature| (1/m) of object `b`'s alive primitives."""
    alive = torch.as_tensor(alive)
    if not alive.any():
        return None, None
    taper = out['tapering'][b][alive].abs().max() if 'tapering' in out else torch.zeros(())
    bend = out['bending_k'][b][alive].abs().max() if 'bending_k' in out else torch.zeros(())
    return float(taper), float(bend)


def export(handler, names, out_dir, resolution):
    """
    PLY pair per object so the fit can be inspected on a machine that has a display.

    Written with trimesh rather than the upstream helpers: SuperFlex dropped `export_o3d_pc`
    and its segmented clouds are plain arrays, not Open3D clouds.
    """
    import trimesh

    os.makedirs(out_dir, exist_ok=True)
    meshes, pcs = handler.get_meshes(resolution=resolution), handler.get_segmented_pcs()
    for name, mesh, pc in zip(names, meshes, pcs):
        stem = os.path.splitext(name)[0]
        if mesh is not None:
            mesh.export(os.path.join(out_dir, f'{stem}_sq.ply'))
        colors = (np.clip(np.asarray(pc.colors), 0.0, 1.0) * 255).astype(np.uint8)
        trimesh.PointCloud(np.asarray(pc.points), colors=colors).export(
            os.path.join(out_dir, f'{stem}_seg.ply'))
    print(f'\nExported {len(names)} mesh/cloud pairs to {out_dir}')


def show(handler, resolution):
    import time

    import viser
    server = viser.ViserServer()
    server.scene.set_up_direction([0.0, 1.0, 0.0])

    for i, mesh in enumerate(handler.get_meshes(resolution=resolution)):
        if mesh is not None:
            server.scene.add_mesh_trimesh(f'/sq_{i}', mesh=mesh)
    for i, pc in enumerate(handler.get_segmented_pcs()):
        server.scene.add_point_cloud(f'/pc_{i}', points=np.asarray(pc.points),
                                     colors=np.asarray(pc.colors), point_size=0.002)

    print('\nviser running at http://localhost:8080  (Ctrl-C to stop)')
    while True:
        time.sleep(10.0)


if __name__ == '__main__':
    main()
