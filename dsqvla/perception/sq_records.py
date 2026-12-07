"""
Flat superquadric records and display helpers for the runner's per-instance results.

ROS-free copy of the helpers in `src/intel_realsense/intel_realsense/superdec_node.py`.
"""
import numpy as np
import torch

from dsqvla.perception.deformable_sq import surface_mesh

# One record per superquadric, in the frame of the input cloud:
# centre (m), orientation quaternion, half-axes (m), exponents (profile, section), tapering
# (dimensionless), bending curvature (1/m) and angle (rad) per axis in SuperFlex's (z, x, y)
# order, then the instance id. Deformation fields are 0 for a rigid checkpoint.
SUPERQUADRIC_FIELDS = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'sx', 'sy', 'sz',
                       'eps_prof', 'eps_sect', 'taper_x', 'taper_y',
                       'bend_k_z', 'bend_k_x', 'bend_k_y', 'bend_a_z', 'bend_a_x', 'bend_a_y')
SUPERQUADRIC_DTYPE = np.dtype([(name, '<f4') for name in SUPERQUADRIC_FIELDS]
                              + [('instance', '<i4')])


def quaternion_from_matrix(rotation):
    """Shepperd's method: pick the largest component first to avoid a near-zero divisor."""
    trace = np.trace(rotation)
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array([(rotation[2, 1] - rotation[1, 2]) * s,
                         (rotation[0, 2] - rotation[2, 0]) * s,
                         (rotation[1, 0] - rotation[0, 1]) * s, 0.25 / s])
    i = int(np.argmax(np.diag(rotation)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k])
    q = np.empty(4)
    q[3] = (rotation[k, j] - rotation[j, k]) / s
    q[i] = 0.25 * s
    q[j] = (rotation[j, i] + rotation[i, j]) / s
    q[k] = (rotation[k, i] + rotation[i, k]) / s
    return q


def superquadric_records(labels, results):
    """Pack every primitive of every instance into one SUPERQUADRIC_DTYPE array."""
    rows = []
    for label, result in zip(labels, results):
        count = result['scale'].shape[0]
        record = np.zeros(count, SUPERQUADRIC_DTYPE)
        for i, axis in enumerate('xyz'):
            record[axis] = result['trans'][:, i]
            record['s' + axis] = result['scale'][:, i]
        quaternions = np.array([quaternion_from_matrix(r) for r in result['rotate']])
        quaternions = quaternions.reshape(count, 4)
        for i, name in enumerate(('qx', 'qy', 'qz', 'qw')):
            record[name] = quaternions[:, i]
        record['eps_prof'], record['eps_sect'] = result['shape'][:, 0], result['shape'][:, 1]
        if 'tapering' in result:
            record['taper_x'] = result['tapering'][:, 0]
            record['taper_y'] = result['tapering'][:, 1]
        if 'bending_k' in result:
            for i, axis in enumerate('zxy'):
                record['bend_k_' + axis] = result['bending_k'][:, i]
                record['bend_a_' + axis] = result['bending_a'][:, i]
        record['instance'] = label
        rows.append(record)
    return np.concatenate(rows) if rows else np.zeros(0, SUPERQUADRIC_DTYPE)


def world_mesh(result, resolution=12):
    """One triangle mesh, vertices (P V, 3) in the input frame and faces (P F, 3), of all of
    an instance's primitives."""
    params = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in result.items()}
    vertices, faces = surface_mesh(params, resolution)
    count, per_primitive = vertices.shape[0], vertices.shape[1]
    offsets = per_primitive * torch.arange(count)[:, None, None]
    return vertices.reshape(-1, 3).numpy(), (faces[None] + offsets).reshape(-1, 3).numpy()
