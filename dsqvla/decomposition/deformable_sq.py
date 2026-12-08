"""
Deformable superquadrics (SuperFlex): implicit function, radial distance and surface.

SuperFlex extends a SuperDec superquadric with tapering along its z axis and bending about its
z, x and y axes. A canonical point is tapered, then bent about y, x and z, then moved rigidly:

    x = R · B_z(B_x(B_y(T(x_can)))) + t

The implicit function undoes that chain (T⁻¹ ∘ B_y⁻¹ ∘ B_x⁻¹ ∘ B_z⁻¹) in the same order and with
the same radial distance as SuperFlex's training loss (`superflex/loss/utils.py::sdf_batch`),
so the parameters mean here what the network learnt. Without the deformation keys, or with zero
tapering and curvature, every function reduces exactly to its rigid Solina-Bajcsy counterpart
(`rigid_log_inside_outside`), so rigid and deformable primitives are scored by the same code.

Parameters are dicts of tensors with free leading dims `...` and P primitives:
- `scale` (..., P, 3), `shape` (..., P, 2) as (eps_prof, eps_sect), `rotate` (..., P, 3, 3)
  and `trans` (..., P, 3), as in SuperDec;
- optionally `tapering` (..., P, 2) as (kx, ky), and `bending_k`, `bending_a` (..., P, 3): the
  curvature and the direction angle of each bend, in the network's (z, x, y) channel order.
  Curvature is 1 / length, so when the cloud is scaled by c, `bending_k` is divided by c.

Points are (..., N, 3); per-primitive results are (..., P, N).

The radial distance is the Solina-Bajcsy one measured along the ray in the *deformed* local
frame, as in the paper. It is exact on the surface and monotonic around it, but it is not a
Euclidean distance once the primitive bends; use surface samples for Chamfer-type metrics.
"""
import math

import torch

DEFORMATION_KEYS = ('tapering', 'bending_k', 'bending_a')

# Channel of `bending_k` / `bending_a` per axis, and the coordinates (u, v, w) each bend acts
# on: w runs along the bending axis, (u, v) span the plane that holds the bending direction.
BENDING_CHANNEL = {'z': 0, 'x': 1, 'y': 2}
BENDING_ROLES = {'z': (0, 1, 2), 'x': (1, 2, 0), 'y': (2, 0, 1)}

# A surface-grid cosine or sine below this is the rounding error of cos(pi/2) or sin(pi)
# (~4e-8 in float32); raised to eps ~ 0.1 it becomes ~0.18, signed by the rounding error, which
# throws pole and meridian vertices of boxy primitives to the far side of their axis.
POLE_EPS = 1e-6

# Smallest |1 + k z / s_z| divided by when undoing the taper, as in SuperFlex's loss.
TAPER_EPS = 1e-6


def has_deformation(params):
    """Whether `params` carries any SuperFlex deformation key."""
    return any(key in params for key in DEFORMATION_KEYS)


def rigid_log_inside_outside(local, extent, e_prof, e_sect):
    """
    Log of the rigid inside-outside function on canonical points: negative inside, zero on
    the surface. In log space because the 1/eps exponents reach 10 and overflow otherwise.
    """
    logs = 2.0 * torch.log((local / extent).abs().clamp_min(1e-9))
    log_xy = (e_sect / e_prof) * torch.logaddexp(logs[..., 0] / e_sect, logs[..., 1] / e_sect)
    return torch.logaddexp(log_xy, logs[..., 2] / e_prof)


def _split(points, axis):
    i, j, k = BENDING_ROLES[axis]
    return points[..., i], points[..., j], points[..., k]


def _merge(u, v, w, axis):
    coords = [None] * 3
    for index, value in zip(BENDING_ROLES[axis], (u, v, w)):
        coords[index] = value
    return torch.stack(coords, dim=-1)


def bend(points, curvature, angle, axis):
    """
    Bend `points` (..., N, 3) about `axis` with `curvature` and `angle` broadcastable to (..., N).

    The bend is a circular arc of radius 1/k. SuperFlex writes it with 1/k, which in float32
    loses every digit of the displacement once k is small; the same expressions are written
    here in terms of k * w, so k = 0 is exactly the identity.
    """
    u, v, w = _split(points, axis)
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    r = u * cos_a + v * sin_a
    gamma = curvature * w
    # R = 1/k - (1/k - r) cos(gamma) and w' = (1/k - r) sin(gamma), with
    # (1 - cos g) / k = k w^2 / 2 * sinc^2(g / 2) and sin(g) / k = w sinc(g).
    bent_r = (r * torch.cos(gamma)
              + 0.5 * curvature * w * w * torch.sinc(gamma / (2.0 * math.pi)) ** 2)
    bent_w = w * torch.sinc(gamma / math.pi) - r * torch.sin(gamma)
    shift = bent_r - r
    return _merge(u + shift * cos_a, v + shift * sin_a, bent_w, axis)


def unbend(points, curvature, angle, axis):
    """
    Invert `bend` for the same `curvature`, `angle` and `axis`.

    Points within 1/k of the bending direction (the only ones `bend` produces for a primitive
    thinner than its bending radius) are mapped back exactly; farther ones get the branch that
    SuperFlex's loss uses.
    """
    u, v, w = _split(points, axis)
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    bent_r = u * cos_a + v * sin_a
    # gamma = atan2(w, 1/k - R), r = 1/k - |(w, 1/k - R)| and w' = gamma / k, scaled by k.
    a = curvature * w
    b = 1.0 - curvature * bent_r
    rho = torch.hypot(a, b)
    r = (bent_r * (2.0 - curvature * bent_r) - curvature * w * w) / (1.0 + rho)
    flat = curvature == 0
    unbent_w = torch.where(flat, w, torch.atan2(a, b) / torch.where(flat, 1.0, curvature))
    shift = bent_r - r
    return _merge(u - shift * cos_a, v - shift * sin_a, unbent_w, axis)


def taper(points, scale, tapering):
    """Scale x and y by 1 + k z / s_z; `scale` (..., 3) and `tapering` (..., 2) broadcast."""
    factor = 1.0 + tapering * (points[..., 2:] / scale[..., 2:])
    return torch.cat((points[..., :2] * factor, points[..., 2:]), dim=-1)


def untaper(points, scale, tapering):
    """Invert `taper`; the factor keeps its sign but never gets closer to 0 than TAPER_EPS."""
    factor = 1.0 + tapering * (points[..., 2:] / scale[..., 2:])
    factor = torch.where(factor > 0, 1.0, -1.0) * factor.abs().clamp_min(TAPER_EPS)
    return torch.cat((points[..., :2] / factor, points[..., 2:]), dim=-1)


def deform(canonical, params):
    """Canonical local points (..., P, N, 3) to deformed local points: taper, bend y, x, z."""
    points = canonical
    if 'tapering' in params:
        points = taper(points, params['scale'][..., None, :], params['tapering'][..., None, :])
    if 'bending_k' in params:
        curvature, angle = params['bending_k'][..., None, :], params['bending_a'][..., None, :]
        for axis in ('y', 'x', 'z'):
            channel = BENDING_CHANNEL[axis]
            points = bend(points, curvature[..., channel], angle[..., channel], axis)
    return points


def undeform(local, params):
    """Deformed local points (..., P, N, 3) back to canonical: unbend z, x, y, untaper."""
    points = local
    if 'bending_k' in params:
        curvature, angle = params['bending_k'][..., None, :], params['bending_a'][..., None, :]
        for axis in ('z', 'x', 'y'):
            channel = BENDING_CHANNEL[axis]
            points = unbend(points, curvature[..., channel], angle[..., channel], axis)
    if 'tapering' in params:
        points = untaper(points, params['scale'][..., None, :], params['tapering'][..., None, :])
    return points


def to_local(points, params):
    """World points (..., N, 3) into every primitive's frame, (..., P, N, 3)."""
    delta = points[..., None, :, :] - params['trans'][..., :, None, :]
    return torch.einsum('...pji,...pnj->...pni', params['rotate'], delta)


def to_world(local, params):
    """Inverse of `to_local`: (..., P, N, 3) local points to world points."""
    return (torch.einsum('...pij,...pnj->...pni', params['rotate'], local)
            + params['trans'][..., :, None, :])


def log_inside_outside(points, params):
    """Log of the inside-outside function per primitive, (..., P, N); negative inside."""
    canonical = undeform(to_local(points, params), params)
    shape = params['shape'][..., None, :]
    return rigid_log_inside_outside(canonical, params['scale'][..., None, :],
                                    shape[..., 0], shape[..., 1])


def signed_radial_distance(points, params):
    """Radial distance from every point to every primitive, (..., P, N); negative inside."""
    local = to_local(points, params)
    shape = params['shape'][..., None, :]
    log_f = rigid_log_inside_outside(undeform(local, params), params['scale'][..., None, :],
                                     shape[..., 0], shape[..., 1])
    return local.norm(dim=-1) * (1.0 - torch.exp(-0.5 * shape[..., 0] * log_f))


def radial_distance(points, params):
    """Unsigned radial distance, (..., P, N)."""
    return signed_radial_distance(points, params).abs()


def inside(points, params):
    """Whether each point lies strictly inside each primitive, (..., P, N)."""
    return log_inside_outside(points, params) < 0.0


def _signed_pow(value, exponent):
    value = torch.where(value.abs() < POLE_EPS, torch.zeros_like(value), value)
    return value.sign() * value.abs() ** exponent


def surface_grid(params, resolution=16):
    """
    World-frame surface vertices on an (eta, omega) grid, (..., P, R + 1, 2 R + 1, 3).

    Rows run from the bottom pole (eta = -pi/2) to the top one; the first and last columns
    coincide (omega = -pi and pi). x and y carry the section exponent and z the profile one.
    """
    scale = params['scale']
    options = {'device': scale.device, 'dtype': scale.dtype}
    eta = torch.linspace(-math.pi / 2, math.pi / 2, resolution + 1, **options)
    omega = torch.linspace(-math.pi, math.pi, 2 * resolution + 1, **options)
    eta, omega = torch.meshgrid(eta, omega, indexing='ij')
    e_prof = params['shape'][..., 0, None, None]
    e_sect = params['shape'][..., 1, None, None]

    cos_eta = _signed_pow(torch.cos(eta), e_prof)
    canonical = torch.stack((cos_eta * _signed_pow(torch.cos(omega), e_sect),
                             cos_eta * _signed_pow(torch.sin(omega), e_sect),
                             _signed_pow(torch.sin(eta), e_prof)), dim=-1)
    canonical = canonical * scale[..., None, None, :]
    world = to_world(deform(canonical.flatten(-3, -2), params), params)
    return world.unflatten(-2, eta.shape)


def surface_samples(params, resolution=16):
    """
    Quad centres (..., P, S, 3) and quad areas (..., P, S) of every primitive's deformed surface,
    with pole and meridian vertices kept on their axes (see POLE_EPS).
    """
    grid = surface_grid(params, resolution)
    corner = grid[..., :-1, :-1, :]
    right, up, far = grid[..., :-1, 1:, :], grid[..., 1:, :-1, :], grid[..., 1:, 1:, :]
    centres = 0.25 * (corner + right + up + far)
    area = 0.5 * torch.linalg.cross(far - corner, up - right, dim=-1).norm(dim=-1)
    return centres.flatten(-3, -2), area.flatten(-2, -1)


def surface_mesh(params, resolution=12):
    """
    Triangle mesh of every primitive: vertices (..., P, V, 3) and shared faces (F, 3).

    Faces are wound counter-clockwise seen from outside. Pole and seam vertices are duplicated
    rather than welded, so the pole triangles are degenerate (zero area).
    """
    grid = surface_grid(params, resolution)
    height, width = grid.shape[-3], grid.shape[-2]
    index = torch.arange(height * width, device=grid.device).view(height, width)
    a, b = index[:-1, :-1], index[:-1, 1:]
    c, d = index[1:, 1:], index[1:, :-1]
    faces = torch.cat((torch.stack((a, b, c), dim=-1).reshape(-1, 3),
                       torch.stack((a, c, d), dim=-1).reshape(-1, 3)))
    return grid.flatten(-3, -2), faces


def sample_surface(params, count, resolution=32, generator=None):
    """
    Area-uniform random points on the union of the surfaces of one object's primitives.

    `params` holds P primitives without leading dims (filter the alive ones first). Returns
    the points (count, 3) and the primitive each one came from (count,). `generator`, if
    given, must live on the device of `params`.
    """
    vertices, faces = surface_mesh(params, resolution)
    triangles = vertices[:, faces]
    edge1 = triangles[..., 1, :] - triangles[..., 0, :]
    edge2 = triangles[..., 2, :] - triangles[..., 0, :]
    area = 0.5 * torch.linalg.cross(edge1, edge2, dim=-1).norm(dim=-1)

    pick = torch.multinomial(area.flatten(), count, replacement=True, generator=generator)
    corners = triangles.flatten(0, 1)[pick]
    r1, r2 = torch.rand((2, count, 1), generator=generator, device=vertices.device,
                        dtype=vertices.dtype)
    root = r1.sqrt()
    points = ((1.0 - root) * corners[:, 0] + root * (1.0 - r2) * corners[:, 1]
              + root * r2 * corners[:, 2])
    return points, torch.div(pick, faces.shape[0], rounding_mode='floor')
