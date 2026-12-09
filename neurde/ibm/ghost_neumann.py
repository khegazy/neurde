# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ghost-node temperature fill of the continuum IBM for the hybrid thermal modes.

The file implements the sharp-interface temperature step of
[@Lerogeron2025, Sec. 2.4]. It classifies the nodes as solid, fluid or ghost. It projects each ghost
node to an image point through the wall and interpolates ``T`` from the fluid cells
only. Then it enforces:

.. math::

    T(x_{GN}) = T(X_{IP}) - 2 h Q_B

with ``Q_B = 0`` for adiabatic walls, where ``T_{GN} = T_{IP}``.

Readers often take [@Lerogeron2025, Eq. 37] as ``2 h Q_B - T_IP``. At ``Q_B = 0`` this
gives ``-T_IP``. That contradicts the centred-difference rearrangement and the adiabatic
copy statement in the same subsection. Neurde follows the finite-difference form and the
adiabatic text. See ``docs/lattice-boltzmann/continuum-ibm.qmd``.

The momentum no-slip condition stays on the diffuse IBM and Guo path. This module
corrects only the temperature, and the ``G`` population of a dual-population physics, on
the ghost cells. The image-point interpolation uses the same ``δ`` as the force and
energy spreading.

``ibm.manager`` builds the stencils and applies the fills, and
``neurde.obstacles.immersed`` stores a stencil for each obstacle. The file is separate
because the fills need only the delta kernel and the obstacle geometries.

References:
- [@Lerogeron2025, Sec. 2.4]: the sharp-interface temperature step.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import singledispatch

import numpy as np
import torch
from torch import Tensor

from neurde.ibm.delta import (
    DeltaKernel,
    get_delta_kernel,
)
from neurde.obstacles.geometry import (
    BaseObstacle,
    Box,
    Cylinder,
    Mesh,
    Sphere,
)
from neurde.utils.tensor import dtype_eps, tensor_to_numpy


def ghost_mask_from_solid(solid: Tensor) -> Tensor:
    """
    Select the ghost nodes: the solid cells with at least one fluid face neighbour.

    The neighbours wrap periodically. They are 4 in 2D and 6 in 3D, as in
    [@Lerogeron2025, Sec. 2.4.1].

    Args:
        solid: The boolean solid mask, shape ``(nx, ny)`` or ``(nx, ny, nz)``.

    Returns:
        A boolean mask with the shape of ``solid``.

    Raises:
        ValueError: If ``solid`` is not 2D or 3D.
    """
    if solid.ndim not in (2, 3):
        raise ValueError(f"solid mask must be 2D or 3D, got shape {tuple(solid.shape)}")
    fluid = ~solid
    touch = torch.zeros_like(solid)
    for ax in range(solid.ndim):
        touch = touch | torch.roll(fluid, 1, ax) | torch.roll(fluid, -1, ax)
    return solid & touch


def fluid_rim_mask_from_solid(solid: Tensor) -> Tensor:
    """
    Select the fluid cells with at least one solid face neighbour.

    The neighbours wrap periodically. The mask is the complement of
    ``ghost_mask_from_solid`` across the same solid and fluid cut. It is the first fluid
    layer next to the wall. The fluid-side sharp Dirichlet condition uses it.

    Args:
        solid: The boolean solid mask, shape ``(nx, ny)`` or ``(nx, ny, nz)``.

    Returns:
        A boolean mask with the shape of ``solid``.

    Raises:
        ValueError: If ``solid`` is not 2D or 3D.
    """
    if solid.ndim not in (2, 3):
        raise ValueError(f"solid mask must be 2D or 3D, got shape {tuple(solid.shape)}")
    fluid = ~solid
    touch = torch.zeros_like(solid)
    for ax in range(solid.ndim):
        touch = touch | torch.roll(solid, 1, ax) | torch.roll(solid, -1, ax)
    return fluid & touch


@dataclass
class GhostNeumannStencil:
    """
    The ghost indices and the image-point geometry of one obstacle, computed once.

    Args:
        ghost_coords: The lattice indices of the ghost cells, shape ``(N, D)``, int64.
        image_points: The image locations of the ghost cells, shape ``(N, D)``, in
            lattice units.
        h: The distance from each ghost cell center to the wall, shape ``(N,)``, in
            lattice units.
        solid: The boolean solid mask on the spatial grid.
        ghost: The boolean ghost mask on the spatial grid.
    """

    ghost_coords: Tensor  # (N, D) int64 lattice indices
    image_points: Tensor  # (N, D) float image locations
    h: Tensor  # (N,) distance ghost-center → wall
    solid: Tensor  # (*spatial) bool
    ghost: Tensor  # (*spatial) bool

    @property
    def n_ghost(self) -> int:
        """The number of ghost cells."""
        return self.ghost_coords.shape[0]


def _empty_stencil(
    solid: Tensor, ghost: Tensor, *, dim: int, device: torch.device, dtype: torch.dtype
) -> GhostNeumannStencil:
    return GhostNeumannStencil(
        ghost_coords=torch.zeros(0, dim, dtype=torch.int64, device=device),
        image_points=torch.zeros(0, dim, device=device, dtype=dtype),
        h=torch.zeros(0, device=device, dtype=dtype),
        solid=solid,
        ghost=ghost,
    )


@singledispatch
def build_ghost_stencil(
    geometry: BaseObstacle, *, dtype: torch.dtype
) -> GhostNeumannStencil:
    """
    Build the ghost and image stencil of an obstacle.

    The function dispatches on the class of the geometry. A builder registers with
    ``@build_ghost_stencil.register(MyObstacle)``, and a plugin adds one the same way.
    The builder of a geometry can raise ``NotImplementedError`` or ``ValueError``.

    Args:
        geometry: An obstacle with a registered builder: a Box, Cylinder, Sphere or Mesh.
        dtype: The dtype of the float tensors of the stencil.

    Returns:
        The stencil.

    Raises:
        TypeError: If no builder is registered for the class of the geometry.
    """  # noqa: DOC202
    raise TypeError(
        "ghost-node Neumann has no stencil builder for "
        f"{type(geometry).__name__}: register one with build_ghost_stencil.register"
    )


@build_ghost_stencil.register(Box)
def build_box_ghost_stencil(
    geometry: Box, *, dtype: torch.dtype
) -> GhostNeumannStencil:
    """
    Build the ghost and image stencil of an axis-aligned Box solid, 2D or 3D.

    The box includes its ``high`` corner. Each ghost cell projects to the nearest face
    of the box, which lies half a cell outside the inclusive solid. The distance ``h``
    is the distance to that face. The image lies ``2 h`` from the ghost along the
    outward face normal.

    Args:
        geometry: The Box obstacle.
        dtype: The dtype of the float tensors of the stencil.

    Returns:
        The stencil.

    Raises:
        NotImplementedError: If the grid is not 2D or 3D.
    """
    grid = tuple(geometry.spatial_grid)
    dim = len(grid)
    if dim not in (2, 3):
        raise NotImplementedError(f"ghost-node Neumann Box supports 2D/3D, got D={dim}")
    device = geometry.numeric.device
    lo = geometry.low.to(device=device, dtype=dtype).reshape(-1)[:dim]
    hi = geometry.high.to(device=device, dtype=dtype).reshape(-1)[:dim]
    axes = [torch.arange(n, device=device) for n in grid]
    meshes = torch.meshgrid(*axes, indexing="ij")
    solid = torch.ones(grid, dtype=torch.bool, device=device)
    for ax, g in enumerate(meshes):
        solid = solid & (g.to(dtype) >= lo[ax]) & (g.to(dtype) <= hi[ax])
    ghost = ghost_mask_from_solid(solid)
    coords = torch.stack(torch.nonzero(ghost, as_tuple=True), dim=-1)
    if coords.numel() == 0:
        return _empty_stencil(solid, ghost, dim=dim, device=device, dtype=dtype)

    centers = coords.to(dtype=dtype)
    # Outward distance to each AABB face (inclusive solid ± 0.5).
    face_dists = []
    face_normals = []
    for ax in range(dim):
        d_lo = centers[:, ax] - (lo[ax] - 0.5)
        d_hi = (hi[ax] + 0.5) - centers[:, ax]
        face_dists.extend([d_lo, d_hi])
        n_lo = torch.zeros(coords.shape[0], dim, device=device, dtype=dtype)
        n_hi = torch.zeros(coords.shape[0], dim, device=device, dtype=dtype)
        n_lo[:, ax] = -1.0
        n_hi[:, ax] = 1.0
        face_normals.extend([n_lo, n_hi])
    dists = torch.stack(face_dists, dim=-1)
    face = torch.argmin(dists, dim=-1)
    eps = dtype_eps(centers)
    h = dists.gather(1, face.unsqueeze(1)).squeeze(1).clamp_min(0.5 * eps)
    n = torch.stack(face_normals, dim=1)[
        torch.arange(coords.shape[0], device=device), face
    ]
    image = centers + (2.0 * h).unsqueeze(-1) * n
    return GhostNeumannStencil(
        ghost_coords=coords.to(torch.int64),
        image_points=image,
        h=h,
        solid=solid,
        ghost=ghost,
    )


@build_ghost_stencil.register(Cylinder)
def build_cylinder_ghost_stencil(
    geometry: Cylinder, *, dtype: torch.dtype
) -> GhostNeumannStencil:
    """
    Build the ghost and image stencil of a filled 2D Cylinder solid, ``r ≤ R``.

    Each ghost cell projects along the radial direction. The distance ``h`` is
    ``|R - r|`` of the ghost cell. The image lies ``2 h`` from the ghost along the
    outward radial normal.

    Args:
        geometry: The Cylinder obstacle.
        dtype: The dtype of the float tensors of the stencil.

    Returns:
        The stencil.

    Raises:
        NotImplementedError: If the grid is not 2D. Use a Sphere in 3D.
    """
    grid = tuple(geometry.spatial_grid)
    if len(grid) != 2:
        raise NotImplementedError(
            "ghost-node Neumann for Cylinder is 2D-only; use Sphere in 3D"
        )
    nx, ny = grid
    device = geometry.numeric.device
    c = geometry.center.to(device=device, dtype=dtype).reshape(-1)[:2]
    r = geometry.radius
    xs = torch.arange(nx, device=device, dtype=dtype)
    ys = torch.arange(ny, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    solid = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
    ghost = ghost_mask_from_solid(solid)
    coords = torch.stack(torch.nonzero(ghost, as_tuple=True), dim=-1)
    if coords.numel() == 0:
        return _empty_stencil(solid, ghost, dim=2, device=device, dtype=dtype)
    centers = coords.to(dtype=dtype)
    dxy = centers - c.view(1, 2)
    eps = dtype_eps(centers)
    rad = torch.linalg.norm(dxy, dim=-1).clamp_min(eps)
    n = dxy / rad.unsqueeze(-1)
    h = (r - rad).abs().clamp_min(0.5 * eps)
    image = centers + (2.0 * h).unsqueeze(-1) * n
    return GhostNeumannStencil(
        ghost_coords=coords.to(torch.int64),
        image_points=image,
        h=h,
        solid=solid,
        ghost=ghost,
    )


@build_ghost_stencil.register(Sphere)
def build_sphere_ghost_stencil(
    geometry: Sphere, *, dtype: torch.dtype
) -> GhostNeumannStencil:
    """
    Build the ghost and image stencil of a filled 3D Sphere solid, ``r ≤ R``.

    Each ghost cell projects along the radial direction, as for the Cylinder.

    Args:
        geometry: The Sphere obstacle.
        dtype: The dtype of the float tensors of the stencil.

    Returns:
        The stencil.

    Raises:
        NotImplementedError: If the grid is not 3D.
    """
    grid = tuple(geometry.spatial_grid)
    if len(grid) != 3:
        raise NotImplementedError(
            f"ghost-node Neumann for Sphere requires 3D, got D={len(grid)}"
        )
    device = geometry.numeric.device
    c = geometry.center.to(device=device, dtype=dtype).reshape(-1)[:3]
    r = geometry.radius
    axes = [torch.arange(n, device=device, dtype=dtype) for n in grid]
    xx, yy, zz = torch.meshgrid(*axes, indexing="ij")
    solid = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2 <= r * r
    ghost = ghost_mask_from_solid(solid)
    coords = torch.stack(torch.nonzero(ghost, as_tuple=True), dim=-1)
    if coords.numel() == 0:
        return _empty_stencil(solid, ghost, dim=3, device=device, dtype=dtype)
    centers = coords.to(dtype=dtype)
    d = centers - c.view(1, 3)
    eps = dtype_eps(centers)
    rad = torch.linalg.norm(d, dim=-1).clamp_min(eps)
    n = d / rad.unsqueeze(-1)
    h = (r - rad).abs().clamp_min(0.5 * eps)
    image = centers + (2.0 * h).unsqueeze(-1) * n
    return GhostNeumannStencil(
        ghost_coords=coords.to(torch.int64),
        image_points=image,
        h=h,
        solid=solid,
        ghost=ghost,
    )


@build_ghost_stencil.register(Mesh)
def build_mesh_ghost_stencil(
    geometry: Mesh, *, dtype: torch.dtype
) -> GhostNeumannStencil:
    """
    Build the ghost and image stencil of a Mesh solid from the closest surface point.

    The function projects each ghost cell center to the nearest point ``X_w`` on
    ``geometry.surface_mesh``, in lattice coordinates. The image is ``2 X_w - X_G`` and
    ``h = |X_w - X_G|``. On a 2D grid the query lies on the mid-plane in z of the
    extruded mesh.

    Args:
        geometry: The Mesh obstacle.
        dtype: The dtype of the float tensors of the stencil.

    Returns:
        The stencil.

    Raises:
        NotImplementedError: If the grid is not 2D or 3D.
        ValueError: If the geometry has no ``surface_mesh`` or its mask shape differs
            from the grid.
    """
    grid = tuple(geometry.spatial_grid)
    dim = len(grid)
    if dim not in (2, 3):
        raise NotImplementedError(
            f"ghost-node Neumann Mesh supports 2D/3D, got D={dim}"
        )
    mesh = geometry.surface_mesh
    if mesh is None:
        raise ValueError("Mesh hybrid_neumann requires geometry.surface_mesh")
    device = geometry.numeric.device
    solid = geometry.mask.to(device=device)
    if tuple(solid.shape) != grid:
        raise ValueError(f"Mesh mask shape {tuple(solid.shape)} != spatial_grid {grid}")
    ghost = ghost_mask_from_solid(solid)
    coords = torch.stack(torch.nonzero(ghost, as_tuple=True), dim=-1)
    if coords.numel() == 0:
        return _empty_stencil(solid, ghost, dim=dim, device=device, dtype=dtype)

    centers = tensor_to_numpy(coords.to(dtype=torch.float64))
    if dim == 2:
        # Mid-plane z of the extruded mesh (same convention as 2D markers).
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        z_mid = 0.5 * (bounds[0, 2] + bounds[1, 2])
        query = np.column_stack(
            [centers[:, 0], centers[:, 1], np.full(centers.shape[0], z_mid)]
        )
    else:
        query = centers

    closest, distance, _tid = mesh.nearest.on_surface(query)
    closest = np.asarray(closest, dtype=np.float64)
    distance = np.asarray(distance, dtype=np.float64)
    if dim == 2:
        wall = closest[:, :2]
        ghost_xy = centers
    else:
        wall = closest
        ghost_xy = centers
    # Reflection through the wall point.
    image = 2.0 * wall - ghost_xy
    h = np.maximum(distance, 0.5 * dtype_eps(torch.float64))
    return GhostNeumannStencil(
        ghost_coords=coords.to(torch.int64),
        image_points=torch.as_tensor(image, device=device, dtype=dtype),
        h=torch.as_tensor(h, device=device, dtype=dtype),
        solid=solid,
        ghost=ghost,
    )


def interpolate_temperature_at_points(
    temperature: Tensor,
    points: Tensor,
    *,
    fluid_mask: Tensor,
    kernel: DeltaKernel | str | None = None,
) -> Tensor:
    """
    Interpolate the temperature at points, from the fluid cells only.

    The stencil excludes the solid and ghost cells. The function renormalizes the
    weights over the fluid support ([@Lerogeron2025, Eq. 35]). It uses the
    same ``δ`` as the diffuse IBM.

    Args:
        temperature: The temperature field, shape ``(B, 1, *spatial)``.
        points: The points, shape ``(N, D)``, in lattice units.
        fluid_mask: The boolean mask of the cells that may contribute, on the spatial
            grid.
        kernel: The delta kernel, its name, or ``None`` for the default.

    Returns:
        The temperature at the points, shape ``(B, 1, N)``.

    Raises:
        ValueError: If the shapes of ``temperature``, ``points`` and ``fluid_mask`` do
            not match.
        NotImplementedError: If the grid is not 2D or 3D.
    """
    k = get_delta_kernel(kernel)
    if temperature.ndim < 3 or temperature.shape[1] != 1:
        raise ValueError(
            f"temperature must be (B,1,*spatial), got {tuple(temperature.shape)}"
        )
    dim = temperature.ndim - 2
    if points.ndim != 2 or points.shape[-1] != dim:
        raise ValueError(
            f"points must be (N, {dim}) for this field, got {tuple(points.shape)}"
        )
    if fluid_mask.shape != temperature.shape[2:]:
        raise ValueError(
            f"fluid_mask {tuple(fluid_mask.shape)} != "
            f"grid {tuple(temperature.shape[2:])}"
        )

    spatial = tuple(temperature.shape[2:])
    n = points.shape[0]
    dtype = temperature.dtype
    fluid_f = fluid_mask.to(dtype=dtype)

    from neurde.ibm.forcing import (
        build_separable_stencil_stack,
        gather_stencil_samples,
    )

    idx_stack, w_stack = build_separable_stencil_stack(
        points,
        spatial,
        kernel=k,
        onesided=False,
    )
    k_max = w_stack.shape[1]
    if dim == 2:
        fluid_at = fluid_f[idx_stack[..., 0], idx_stack[..., 1]]
    elif dim == 3:
        fluid_at = fluid_f[idx_stack[..., 0], idx_stack[..., 1], idx_stack[..., 2]]
    else:
        raise NotImplementedError(f"ghost interpolate supports 2D/3D, got D={dim}")
    wm = w_stack * fluid_at.to(dtype=dtype)
    num = (
        gather_stencil_samples(temperature, idx_stack) * wm.view(1, 1, n, k_max)
    ).sum(dim=-1)
    den = wm.sum(dim=-1, keepdim=True).view(1, 1, n)
    return num / den.clamp_min(dtype_eps(temperature))


def apply_adiabatic_ghost_temperature(
    temperature: Tensor,
    stencil: GhostNeumannStencil,
    *,
    wall_temperature_gradient: float = 0.0,
    kernel: DeltaKernel | str | None = None,
) -> Tensor:
    """
    Write the Neumann temperature on the ghost cells.

    The centred difference of [@Lerogeron2025, Sec. 2.4.3] gives::

        (T_IP - T_GN) / (2 h) = Q_B
        T_GN = T_IP - 2 h Q_B

    The adiabatic case ``Q_B = 0`` gives ``T_GN = T_IP``, a copy, as the same subsection
    states. The code does not use the form ``2 h Q_B - T_IP`` of
    [@Lerogeron2025, Eq. 37]. At zero flux it would negate ``T_IP``. See the continuum-ibm Quarto notes.

    Args:
        temperature: The temperature field, shape ``(B, 1, *spatial)``.
        stencil: The ghost stencil of the obstacle.
        wall_temperature_gradient: The normal temperature gradient ``Q_B``, a temperature
            per cell. The default 0 is the adiabatic wall.
        kernel: The delta kernel for the image-point interpolation, its name, or
            ``None`` for the default.

    Returns:
        The updated temperature. It is ``temperature`` itself when the stencil has no
        ghost cell.
    """
    if stencil.n_ghost == 0:
        return temperature
    fluid = ~stencil.solid
    t_ip = interpolate_temperature_at_points(
        temperature,
        stencil.image_points,
        fluid_mask=fluid,
        kernel=kernel,
    )  # (B,1,N)
    h = stencil.h.view(1, 1, -1)
    t_gn = (t_ip - 2.0 * h * wall_temperature_gradient).squeeze(1)  # (B, N)
    out = temperature.clone()
    coords = tuple(
        stencil.ghost_coords[:, d] for d in range(stencil.ghost_coords.shape[-1])
    )
    out[(slice(None), 0, *coords)] = t_gn
    return out


def apply_dirichlet_ghost_temperature(
    temperature: Tensor,
    stencil: GhostNeumannStencil,
    *,
    wall_temperature: float,
    kernel: DeltaKernel | str | None = None,
    reconstruction: str = "reflect",
) -> Tensor:
    """
    Write the Dirichlet temperature on the ghost cells.

    The wall sits midway between the ghost cell and its image, as for the hybrid Neumann
    fill. The momentum no-slip condition stays on the diffuse IBM. This function
    sharpens only the isothermal temperature constraint.

    ``reconstruction`` selects the ghost value. It ignores case.

    - ``reflect``: linear wall-face Dirichlet, ``T_GN = 2 T_B - T_IP``. This is the
      default.
    - ``clamp``: ``T_GN = T_B``, Dirichlet at the ghost centers.

    Args:
        temperature: The temperature field, shape ``(B, 1, *spatial)``.
        stencil: The ghost stencil of the obstacle.
        wall_temperature: The wall temperature ``T_B``.
        kernel: The delta kernel for the image-point interpolation, its name, or
            ``None`` for the default. Only ``reflect`` uses it.
        reconstruction: The ghost value, ``reflect`` or ``clamp``.

    Returns:
        The updated temperature. It is ``temperature`` itself when the stencil has no
        ghost cell.

    Raises:
        ValueError: If ``reconstruction`` is not ``reflect`` or ``clamp``.
    """
    if stencil.n_ghost == 0:
        return temperature
    mode = reconstruction.lower()
    if mode == "clamp":
        t_gn = temperature.new_full(
            (temperature.shape[0], stencil.n_ghost), wall_temperature
        )
    elif mode == "reflect":
        fluid = ~stencil.solid
        t_ip = interpolate_temperature_at_points(
            temperature,
            stencil.image_points,
            fluid_mask=fluid,
            kernel=kernel,
        )  # (B,1,N)
        t_gn = (2.0 * wall_temperature - t_ip).squeeze(1)  # (B, N)
    else:
        raise ValueError(
            f"unknown Dirichlet reconstruction {reconstruction!r}; use reflect | clamp"
        )
    out = temperature.clone()
    coords = tuple(
        stencil.ghost_coords[:, d] for d in range(stencil.ghost_coords.shape[-1])
    )
    out[(slice(None), 0, *coords)] = t_gn
    return out


def apply_dirichlet_fluid_temperature(
    temperature: Tensor,
    solid: Tensor,
    *,
    wall_temperature: float,
) -> tuple[Tensor, Tensor]:
    """
    Clamp the fluid face-neighbour rim of the solid to the wall temperature ``T_B``.

    Args:
        temperature: The temperature field, shape ``(B, 1, *spatial)``.
        solid: The boolean solid mask on the spatial grid.
        wall_temperature: The wall temperature ``T_B``.

    Returns:
        The updated temperature and the rim coordinates, shape ``(N, D)``, int64. The
        caller uses them to overwrite ``G``. An empty rim returns ``temperature`` itself
        and ``N = 0`` coordinates.
    """
    rim = fluid_rim_mask_from_solid(solid)
    coords = torch.stack(torch.nonzero(rim, as_tuple=True), dim=-1)
    if coords.numel() == 0:
        return temperature, coords
    out = temperature.clone()
    idx = tuple(coords[:, d] for d in range(coords.shape[-1]))
    out[(slice(None), 0, *idx)] = wall_temperature
    return out, coords
