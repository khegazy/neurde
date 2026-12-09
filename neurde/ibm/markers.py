# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Lagrangian surface markers of the continuum IBM.

The file places markers on the surface of a Cylinder, Sphere, Box or Mesh obstacle. Each
marker has a position, a surface weight ``Δs`` and an outward normal. The file also
holds the rigid-rotation and the radial velocities of the markers.

``ibm.manager`` imports ``markers_for_geometry`` to place markers and the velocity
helpers to set the desired velocity. ``ibm.blanked`` imports the rotation field. The
file is separate because it needs only the obstacle geometry types and no manager or
solver state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import singledispatch
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from neurde.obstacles.geometry import (
    BaseObstacle,
    Box,
    Cylinder,
    Mesh,
    Sphere,
)
from neurde.utils.tensor import dtype_eps, tensor_to_numpy

if TYPE_CHECKING:
    import trimesh


def cylinder_surface_markers(
    *,
    center: Tensor | list[float],
    radius: float,
    spatial_grid: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    spacing: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Place markers on the circumference of a 2D disk.

    The coordinates are cell-center lattice coordinates. The marker count is
    ``max(8, ceil(2π R / spacing))``, and each marker carries the arc length
    ``2π R / N``, close to ``spacing``.

    Args:
        center: The center of the disk, 2 coordinates in lattice units.
        radius: The radius of the disk, in lattice units.
        spatial_grid: The grid size. Its length must be 2.
        device: The device of the result.
        dtype: The dtype of the result.
        spacing: The target marker spacing, in lattice units.

    Returns:
        The positions, shape ``(N, 2)``, the arc length of each marker, shape ``(N,)``,
        and the outward unit normals, shape ``(N, 2)``. For a filled disk the normals
        point into the fluid.

    Raises:
        NotImplementedError: If ``spatial_grid`` is not 2D.
        ValueError: If ``radius`` is not positive.
    """
    if len(spatial_grid) != 2:
        raise NotImplementedError("continuum IBM cylinder markers are 2D-only for now")
    r = radius
    if r <= 0:
        raise ValueError(f"cylinder radius must be positive, got {r}")
    n = max(8, math.ceil(2.0 * math.pi * r / spacing))
    theta = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=device, dtype=dtype)[:-1]
    c = torch.as_tensor(center, device=device, dtype=dtype).reshape(-1)[:2]
    pos = torch.stack(
        [c[0] + r * torch.cos(theta), c[1] + r * torch.sin(theta)],
        dim=-1,
    )
    ds = torch.full((n,), 2.0 * math.pi * r / n, device=device, dtype=dtype)
    normals = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
    return pos, ds, normals


def sphere_surface_markers(
    *,
    center: Tensor | list[float],
    radius: float,
    spatial_grid: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    spacing: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Place markers on a sphere surface with a Fibonacci lattice.

    The marker count is ``N = max(32, ceil(4π R² / spacing²))``. Each marker carries the
    area ``ΔA = 4π R² / N``, close to ``spacing²``.

    Args:
        center: The center of the sphere, 3 coordinates in lattice units.
        radius: The radius of the sphere, in lattice units.
        spatial_grid: The grid size. Its length must be 3.
        device: The device of the result.
        dtype: The dtype of the result.
        spacing: The target marker spacing, in lattice units.

    Returns:
        The positions, shape ``(N, 3)``, the area of each marker, shape ``(N,)``, and
        the outward unit normals, shape ``(N, 3)``.

    Raises:
        NotImplementedError: If ``spatial_grid`` is not 3D.
        ValueError: If ``radius`` is not positive.
    """
    if len(spatial_grid) != 3:
        raise NotImplementedError(
            "continuum IBM sphere markers require a 3D spatial_grid "
            f"(got D={len(spatial_grid)}; use Cylinder for 2D disks)"
        )
    r = radius
    if r <= 0:
        raise ValueError(f"sphere radius must be positive, got {r}")
    area = 4.0 * math.pi * r * r
    n = max(32, math.ceil(area / (spacing * spacing)))
    # Fibonacci / golden-spiral lattice on S² (nearly equal area).
    i = torch.arange(n, device=device, dtype=dtype)
    # cosφ = 1 - 2(i+1/2)/N  →  φ ∈ (0, π)
    cos_phi = 1.0 - 2.0 * (i + 0.5) / float(n)
    sin_phi = torch.sqrt(torch.clamp(1.0 - cos_phi * cos_phi, min=0.0))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    c = torch.as_tensor(center, device=device, dtype=dtype).reshape(-1)[:3]
    normals = torch.stack(
        [
            sin_phi * torch.cos(theta),
            sin_phi * torch.sin(theta),
            cos_phi,
        ],
        dim=-1,
    )
    pos = c.view(1, 3) + r * normals
    ds = torch.full((n,), area / float(n), device=device, dtype=dtype)
    return pos, ds, normals


def radial_normal_velocity(
    positions: Tensor,
    center: Tensor | list[float],
    radius_dot: float,
) -> Tensor:
    """
    Return the marker velocity of an expanding or contracting Cylinder or Sphere.

    The velocity is ``u = R_dot n_hat`` with ``n_hat = (X - c) / ||X - c||``.

    Args:
        positions: The marker coordinates ``X``, shape ``(N, D)``.
        center: The center ``c`` of the obstacle.
        radius_dot: The rate of change ``R_dot`` of the radius.

    Returns:
        The velocities, shape ``(N, D)``.

    Raises:
        ValueError: If ``positions`` is not 2D.
    """
    if positions.ndim != 2:
        raise ValueError(f"positions must be (N, D), got {tuple(positions.shape)}")
    dim = positions.shape[-1]
    c = torch.as_tensor(center, device=positions.device, dtype=positions.dtype).reshape(
        -1
    )[:dim]
    d = positions - c
    nrm = torch.linalg.norm(d, dim=-1).clamp_min(dtype_eps(d))
    return (radius_dot * d) / nrm.unsqueeze(-1)


def angular_velocity_vector(
    omega: float | Sequence[float] | Tensor,
    *,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """
    Normalize an angular velocity to a vector of length 3.

    In 2D, a scalar is ``ω_z``, the rotation in the plane. A tensor of length 1 or 3 is
    also valid. In 3D, the input must have length 3. The source is the YAML option or
    the ``angular_velocity`` of the obstacle.

    Args:
        omega: The angular velocity. A float, a sequence or a tensor.
        dim: The number of spatial dimensions, 2 or 3.
        device: The device of the result.
        dtype: The dtype of the result.

    Returns:
        The vector ``(ω_x, ω_y, ω_z)``. In 2D, ``ω_x`` and ``ω_y`` are 0.

    Raises:
        ValueError: If the input has a form that is not valid for ``dim``. A 3D scalar
            is an example.
    """
    if isinstance(omega, (float, int)):
        if dim == 2:
            return torch.tensor([0.0, 0.0, omega], device=device, dtype=dtype)
        raise ValueError(
            "3D angular_velocity must be a length-3 vector [ωx, ωy, ωz], "
            f"got scalar {omega!r}"
        )
    w = torch.as_tensor(omega, device=device, dtype=dtype).reshape(-1)
    if dim == 2:
        if w.numel() == 1:
            return torch.tensor([0.0, 0.0, float(w[0])], device=device, dtype=dtype)
        if w.numel() == 3:
            return w
        raise ValueError(
            f"2D angular_velocity must be a scalar ωz or length-3, got {tuple(w.shape)}"
        )
    if w.numel() != 3:
        raise ValueError(
            f"3D angular_velocity must have length 3, got {tuple(w.shape)}"
        )
    return w


def rigid_rotation_velocity(
    positions: Tensor,
    center: Tensor | list[float],
    omega: float | Sequence[float] | Tensor,
) -> Tensor:
    """
    Return the rigid-rotation velocity ``u = ω × (X - c)`` at points.

    In 2D, ``ω`` is ``ω_z`` or a vector of length 3.

    Args:
        positions: The points ``X``, shape ``(N, D)``.
        center: The center of rotation ``c``.
        omega: The angular velocity. See :func:`angular_velocity_vector`.

    Returns:
        The velocities, shape ``(N, D)``.

    Raises:
        ValueError: If ``positions`` is not 2D.
    """
    if positions.ndim != 2:
        raise ValueError(f"positions must be (N, D), got {tuple(positions.shape)}")
    dim = positions.shape[-1]
    device, dtype = positions.device, positions.dtype
    c = torch.as_tensor(center, device=device, dtype=dtype).reshape(-1)[:dim]
    w = angular_velocity_vector(omega, dim=dim, device=device, dtype=dtype)
    r = positions - c
    if dim == 2:
        # u = (-ωz * y, ωz * x)
        return torch.stack([-w[2] * r[:, 1], w[2] * r[:, 0]], dim=-1)
    # 3D cross product
    return torch.stack(
        [
            w[1] * r[:, 2] - w[2] * r[:, 1],
            w[2] * r[:, 0] - w[0] * r[:, 2],
            w[0] * r[:, 1] - w[1] * r[:, 0],
        ],
        dim=-1,
    )


def rigid_rotation_velocity_field(
    *,
    spatial_grid: tuple[int, ...],
    center: Tensor | list[float],
    omega: float | Sequence[float] | Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """
    Return the Eulerian rigid-rotation velocity ``u = ω × (x - c)`` on the lattice.

    Args:
        spatial_grid: The grid size along each axis.
        center: The center of rotation ``c``, in lattice units.
        omega: The angular velocity. See :func:`angular_velocity_vector`.
        device: The device of the result.
        dtype: The dtype of the result.

    Returns:
        The velocity field, shape ``(D, *spatial_grid)``.
    """
    dim = len(spatial_grid)
    axes = [torch.arange(n, device=device, dtype=dtype) for n in spatial_grid]
    meshes = torch.meshgrid(*axes, indexing="ij")
    # (prod, D)
    coords = torch.stack([m.reshape(-1) for m in meshes], dim=-1)
    u = rigid_rotation_velocity(coords, center, omega)
    return u.T.reshape(dim, *spatial_grid)


def box_surface_markers(
    *,
    low: Tensor | list[int],
    high: Tensor | list[int],
    spatial_grid: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    spacing: float = 1.0,
    faces: str | Sequence[str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Place markers on the edges of an axis-aligned 2D box.

    The corners are inclusive lattice indices. The exterior face sits halfway between
    the solid and the fluid. The markers lie on the outer perimeter at a half-cell
    offset from the solid bounding box.

    When the box spans the full grid in one direction, the function omits the end-cap
    faces of that direction. A typical case is a Couette plate across a periodic strip.
    Otherwise the left and right markers sit on the same periodic seam and double-count
    the force. The force then blows up at the wrap corners.

    ``faces`` selects which of the remaining edges to keep:

    - ``None`` or ``"all"``: both y-faces and both x-faces, as far as they remain.
    - ``"channel"``: for a horizontal Couette plate, only the face toward the middle of
      the domain in y. This omits the wrap-around outer face.
    - A sequence of ``y_low``, ``y_high``, ``x_low`` and ``x_high``.

    Args:
        low: The low corner of the solid, 2 lattice indices.
        high: The high corner of the solid, 2 lattice indices.
        spatial_grid: The grid size. Its length must be 2.
        device: The device of the result.
        dtype: The dtype of the result.
        spacing: The target marker spacing, in lattice units.
        faces: The faces to keep, as described above.

    Returns:
        The positions, shape ``(N, 2)``, the length of each marker, shape ``(N,)``, and
        the outward (solid to fluid) unit normals of each face, shape ``(N, 2)``.

    Raises:
        NotImplementedError: If ``spatial_grid`` is not 2D.
        ValueError: If ``faces`` names an invalid face, or if no surface edge remains.
    """
    if len(spatial_grid) != 2:
        raise NotImplementedError("continuum IBM box markers are 2D-only for now")
    nx, ny = spatial_grid[0], spatial_grid[1]
    lo = torch.as_tensor(low, device=device, dtype=dtype).reshape(-1)[:2]
    hi = torch.as_tensor(high, device=device, dtype=dtype).reshape(-1)[:2]
    # Outer face midlines (halfway outside the inclusive solid).
    x0, y0 = lo[0] - 0.5, lo[1] - 0.5
    x1, y1 = hi[0] + 0.5, hi[1] + 0.5
    span_x = int(lo[0].item()) <= 0 and int(hi[0].item()) >= nx - 1
    span_y = int(lo[1].item()) <= 0 and int(hi[1].item()) >= ny - 1

    def _edge(
        a0: Tensor,
        a1: Tensor,
        fixed: Tensor,
        axis_fixed: int,
        normal_xy: tuple[float, float],
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Use absolute length — reverse-traversal edges (a1 < a0) are only for
        # corner bookkeeping; negative length made ceil(n) collapse to 2 and
        # produced a single marker with Δs = −L (Couette blow-up).
        length = abs(float(a1 - a0))
        empty_n = torch.zeros(0, 2, device=device, dtype=dtype)
        empty_s = torch.zeros(0, device=device, dtype=dtype)
        if length <= 0.0:
            return empty_n, empty_s, empty_n
        n = max(2, math.ceil(length / spacing))
        t = torch.linspace(float(a0), float(a1), n, device=device, dtype=dtype)
        # Drop last point to avoid double-counting corners with the next edge.
        t = t[:-1]
        n = t.numel()
        if n == 0:
            return empty_n, empty_s, empty_n
        pos = torch.zeros(n, 2, device=device, dtype=dtype)
        free = 1 - axis_fixed
        pos[:, free] = t
        pos[:, axis_fixed] = fixed
        ds = torch.full((n,), length / float(n), device=device, dtype=dtype)
        nrm = (
            torch.tensor(normal_xy, device=device, dtype=dtype).view(1, 2).expand(n, -1)
        )
        return pos, ds, nrm.clone()

    want: set[str] | None
    if faces is None or faces == "all":
        want = None
    elif faces == "channel":
        # Horizontal plate: keep the face toward mid-y (main Couette gap).
        cy = 0.5 * (float(lo[1].item()) + float(hi[1].item()))
        mid = 0.5 * float(ny - 1)
        want = {"y_high"} if cy < mid else {"y_low"}
    elif isinstance(faces, str):
        want = {faces}
    else:
        want = set(faces)
    if want is not None:
        allowed = {"y_low", "y_high", "x_low", "x_high"}
        bad = want - allowed
        if bad:
            raise ValueError(
                f"box_surface_markers faces={sorted(bad)!r} invalid; "
                f"use subset of {sorted(allowed)} or 'all'/'channel'"
            )

    parts: list[tuple[Tensor, Tensor, Tensor]] = []
    if not span_y:
        if want is None or "y_low" in want:
            parts.append(_edge(x0, x1, y0, 1, (0.0, -1.0)))  # bottom
        if want is None or "y_high" in want:
            parts.append(_edge(x1, x0, y1, 1, (0.0, 1.0)))  # top (reverse)
    if not span_x:
        if want is None or "x_high" in want:
            parts.append(_edge(y0, y1, x1, 0, (1.0, 0.0)))  # right
        if want is None or "x_low" in want:
            parts.append(_edge(y1, y0, x0, 0, (-1.0, 0.0)))  # left (reverse)
    if not parts:
        raise ValueError(
            "box_surface_markers: no surface edges remain "
            f"(span_x={span_x}, span_y={span_y}, faces={faces!r})"
        )
    pos = torch.cat([p for p, _, _ in parts if p.numel()], dim=0)
    ds = torch.cat([d for _, d, _ in parts if d.numel()], dim=0)
    normals = torch.cat([n for _, _, n in parts if n.numel()], dim=0)
    return pos, ds, normals


def _sample_closed_polyline(
    verts: np.ndarray,
    *,
    spacing: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Uniform arc-length samples on a closed 2D polyline with edge normals."""
    pts = np.asarray(verts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError(f"polyline must be (M, 2) with M>=2, got {pts.shape}")
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    seg = np.diff(pts, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    total = float(seglen.sum())
    if total <= 0.0:
        raise ValueError("polyline has zero length")
    n = max(8, math.ceil(total / spacing))
    targets = np.linspace(0.0, total, n, endpoint=False)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    out = np.empty((n, 2), dtype=np.float64)
    nrm = np.empty((n, 2), dtype=np.float64)
    for i, t in enumerate(targets):
        j = int(np.searchsorted(cum, t, side="right") - 1)
        j = min(max(j, 0), len(seglen) - 1)
        denom = seglen[j] if seglen[j] > 0.0 else 1.0
        alpha = (t - cum[j]) / denom
        out[i] = pts[j] + alpha * (pts[j + 1] - pts[j])
        # Outward for CCW solid loops: rotate tangent 90° CW → (dy, -dx).
        tx, ty = float(seg[j, 0]), float(seg[j, 1])
        inv = 1.0 / denom
        nrm[i] = (ty * inv, -tx * inv)
    pos = torch.as_tensor(out, device=device, dtype=dtype)
    normals = torch.as_tensor(nrm, device=device, dtype=dtype)
    ds = torch.full((n,), total / float(n), device=device, dtype=dtype)
    return pos, ds, normals


def _midplane_section_loops(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """
    Return the closed xy polylines of a mid-z section of a watertight surface mesh.

    The polylines match the 2D Mesh voxelization, which collapses z by OR. The markers
    live on the extruded silhouette in lattice index space.

    Args:
        mesh: The watertight surface mesh.

    Returns:
        One array of shape ``(M, 2)`` for each loop. The list is empty when the mesh has
        no section.
    """
    import trimesh

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if bounds.shape != (2, 3):
        return []
    z0, z1 = float(bounds[0, 2]), float(bounds[1, 2])
    if z1 <= z0:
        return []
    z_mid = 0.5 * (z0 + z1)
    section = mesh.section(
        plane_origin=[0.0, 0.0, z_mid],
        plane_normal=[0.0, 0.0, 1.0],
    )
    if section is None:
        return []
    to_2d = getattr(section, "to_2D", None)
    if to_2d is None:
        to_2d = section.to_planar
    planar, transform = to_2d()
    polys = list(getattr(planar, "polygons_full", None) or [])
    loops: list[np.ndarray] = []
    for poly in polys:
        coords = np.asarray(poly.exterior.coords, dtype=np.float64)
        if coords.shape[0] < 2:
            continue
        pts2 = np.column_stack(
            [coords[:, 0], coords[:, 1], np.zeros(coords.shape[0], dtype=np.float64)]
        )
        pts3 = trimesh.transform_points(pts2, transform)
        loops.append(np.asarray(pts3[:, :2], dtype=np.float64))
    return loops


def _order_nearest_neighbor(points: np.ndarray) -> np.ndarray:
    """Greedy closed tour (good enough for convex / simple mask contours)."""
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return pts
    unused = set(range(n))
    order = [0]
    unused.remove(0)
    while unused:
        last = pts[order[-1]]
        nxt = min(unused, key=lambda i: float(np.sum((pts[i] - last) ** 2)))
        order.append(nxt)
        unused.remove(nxt)
    return pts[order]


def _mask_contour_loops(mask: Tensor) -> list[np.ndarray]:
    """
    Return the fallback surface polyline of a 2D solid mask.

    The polyline joins the solid-fluid face midpoints. The function serves a mesh with
    no usable mid-z section, for example one that is flat in z.

    Args:
        mask: The solid mask on the 2D grid.

    Returns:
        A list with one ordered polyline of shape ``(M, 2)``. The list is empty when the
        mask is not 2D or has too few face midpoints.
    """
    m = tensor_to_numpy(mask).astype(bool)
    if m.ndim != 2 or not m.any():
        return []
    nx, ny = m.shape
    pts: list[tuple[float, float]] = []
    for i in range(nx):
        for j in range(ny):
            if not m[i, j]:
                continue
            if i + 1 >= nx or not m[i + 1, j]:
                pts.append((i + 0.5, float(j)))
            if i == 0 or not m[i - 1, j]:
                pts.append((i - 0.5, float(j)))
            if j + 1 >= ny or not m[i, j + 1]:
                pts.append((float(i), j + 0.5))
            if j == 0 or not m[i, j - 1]:
                pts.append((float(i), j - 0.5))
    if len(pts) < 8:
        return []
    unique = np.unique(np.asarray(pts, dtype=np.float64), axis=0)
    return [_order_nearest_neighbor(unique)]


def mesh_surface_markers_3d(
    geometry: Mesh,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Place area-weighted markers on a 3D Mesh with Trimesh ``sample_surface``.

    The marker spacing is a target linear spacing on the surface. The marker count is
    ``N = max(32, ceil(A / spacing²))`` with the surface area ``A``. Each marker has the
    area ``ΔA = A / N``. The normals come from the sampled face. They point outward if
    the mesh is oriented.

    Args:
        geometry: The 3D Mesh obstacle. It must have a ``surface_mesh``.
        spacing: The target marker spacing, in lattice units.
        dtype: The dtype of the result.

    Returns:
        The positions, shape ``(N, 3)``, the area of each marker, shape ``(N,)``, and
        the unit normals, shape ``(N, 3)``.

    Raises:
        ValueError: If the geometry has no ``surface_mesh`` or the mesh area is not
            positive.
        RuntimeError: If ``sample_surface`` does not return points of shape ``(N, 3)``.
    """
    mesh = geometry.surface_mesh
    if mesh is None:
        raise ValueError("3D Mesh continuum IBM markers require geometry.surface_mesh")
    area = float(mesh.area)
    if area <= 0.0:
        raise ValueError(f"Mesh surface area must be positive, got {area}")
    n = max(32, math.ceil(area / (spacing * spacing)))
    from trimesh.sample import sample_surface

    points, face_idx = sample_surface(mesh, count=n)
    device = geometry.numeric.device
    pos = torch.as_tensor(
        np.asarray(points, dtype=np.float64), device=device, dtype=dtype
    )
    if pos.ndim != 2 or pos.shape[-1] != 3:
        raise RuntimeError(
            f"sample_surface expected (N, 3) points, got {tuple(pos.shape)}"
        )
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    nrm = face_normals[np.asarray(face_idx, dtype=np.int64)]
    normals = torch.as_tensor(nrm, device=device, dtype=dtype)
    ds = torch.full(
        (pos.shape[0],), area / float(pos.shape[0]), device=device, dtype=dtype
    )
    return pos, ds, normals


def mesh_surface_markers(
    geometry: Mesh,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Place surface markers on a Mesh obstacle.

    On a 2D grid, the markers sample the mid-z Trimesh section, with the contour of the
    solid mask as a fallback. On a 3D grid, they are the area-weighted
    ``sample_surface`` markers of ``surface_mesh``.

    Args:
        geometry: The Mesh obstacle.
        spacing: The target marker spacing, in lattice units.
        dtype: The dtype of the result.

    Returns:
        The positions, the weight of each marker (length in 2D, area in 3D) and the
        outward unit normals.

    Raises:
        NotImplementedError: If the grid is not 2D or 3D.
        ValueError: If no 2D surface loop can be extracted from the mesh or the mask.
    """
    grid = tuple(geometry.spatial_grid)
    if len(grid) == 3:
        return mesh_surface_markers_3d(geometry, spacing=spacing, dtype=dtype)
    if len(grid) != 2:
        raise NotImplementedError(
            f"continuum IBM Mesh markers support 2D or 3D grids, got D={len(grid)}"
        )
    device = geometry.numeric.device
    mesh = geometry.surface_mesh
    loops: list[np.ndarray] = []
    if mesh is not None:
        loops = _midplane_section_loops(mesh)
    if not loops:
        loops = _mask_contour_loops(geometry.mask)
    if not loops:
        raise ValueError(
            "could not extract 2D surface markers from Mesh "
            "(need a mid-z section or a nonempty solid mask)"
        )
    parts_pos: list[Tensor] = []
    parts_ds: list[Tensor] = []
    parts_n: list[Tensor] = []
    for loop in loops:
        pos, ds, nrm = _sample_closed_polyline(
            loop, spacing=spacing, device=device, dtype=dtype
        )
        parts_pos.append(pos)
        parts_ds.append(ds)
        parts_n.append(nrm)
    return (
        torch.cat(parts_pos, dim=0),
        torch.cat(parts_ds, dim=0),
        torch.cat(parts_n, dim=0),
    )


def refuse_faces(geometry: BaseObstacle, faces: str | Sequence[str] | None) -> None:
    """
    Refuse the ``faces`` option for an obstacle that is not a Box.

    Args:
        geometry: The obstacle that gets the markers.
        faces: The ``ibm.faces`` option. ``None`` and ``"all"`` are no restriction.

    Raises:
        ValueError: If ``faces`` restricts the markers of an obstacle other than a Box.
    """
    if faces is not None and faces != "all":
        raise ValueError(
            f"ibm.faces={faces!r} only applies to Box continuum IBM markers, "
            f"not {type(geometry).__name__}"
        )


@singledispatch
def markers_for_geometry(
    geometry: BaseObstacle,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
    faces: str | Sequence[str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Place surface markers on an obstacle.

    The function dispatches on the class of the geometry. A marker rule registers with
    ``@markers_for_geometry.register(MyObstacle)``, and a plugin adds one the same way.
    An obstacle that authors ``continuum_ibm`` needs a rule and the class flag
    ``continuum_ibm``.

    Args:
        geometry: An obstacle with a registered rule: a Cylinder, Sphere, Box or Mesh.
        spacing: The target marker spacing, in lattice units.
        dtype: The dtype of the result.
        faces: The faces of a Box that carry markers. See :func:`box_surface_markers`.
            Only a Box accepts it.

    Returns:
        The positions ``(N, D)``, the weights ``Δs`` of the markers ``(N,)`` and the
        outward unit normals ``(N, D)``.

    Raises:
        ValueError: If ``faces`` is given for an obstacle that is not a Box.
        TypeError: If no rule is registered for the class of the geometry.
    """  # noqa: DOC202, DOC502
    raise TypeError(
        f"continuum IBM has no surface markers for {type(geometry).__name__}: "
        "register a rule with markers_for_geometry.register"
    )


@markers_for_geometry.register(Cylinder)
def _cylinder_markers(
    geometry: Cylinder,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
    faces: str | Sequence[str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Place the markers on the circle of a Cylinder."""
    refuse_faces(geometry, faces)
    return cylinder_surface_markers(
        center=geometry.center,
        radius=geometry.radius,
        spatial_grid=tuple(geometry.spatial_grid),
        device=geometry.numeric.device,
        dtype=dtype,
        spacing=spacing,
    )


@markers_for_geometry.register(Sphere)
def _sphere_markers(
    geometry: Sphere,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
    faces: str | Sequence[str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Place the markers on the sphere of a Sphere."""
    refuse_faces(geometry, faces)
    return sphere_surface_markers(
        center=geometry.center,
        radius=geometry.radius,
        spatial_grid=tuple(geometry.spatial_grid),
        device=geometry.numeric.device,
        dtype=dtype,
        spacing=spacing,
    )


@markers_for_geometry.register(Box)
def _box_markers(
    geometry: Box,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
    faces: str | Sequence[str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Place the markers on the faces of a Box that ``faces`` keeps."""
    return box_surface_markers(
        low=geometry.low,
        high=geometry.high,
        spatial_grid=tuple(geometry.spatial_grid),
        device=geometry.numeric.device,
        dtype=dtype,
        spacing=spacing,
        faces=faces,
    )


@markers_for_geometry.register(Mesh)
def _mesh_markers(
    geometry: Mesh,
    *,
    spacing: float = 1.0,
    dtype: torch.dtype = torch.float64,
    faces: str | Sequence[str] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Place the markers on the surface mesh of a Mesh."""
    refuse_faces(geometry, faces)
    return mesh_surface_markers(geometry, spacing=spacing, dtype=dtype)
