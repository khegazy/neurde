# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Interpolation, direct forcing and spreading of the continuum IBM.

The file holds the separable delta stencil, ``interpolate_at_markers``,
``spread_from_markers`` and the accelerated direct forcing
``multi_direct_surface_force``. It also holds the helpers of the FODIBM-R target
reconstruction.

``ibm.manager`` calls the transfers every step. ``mls``, ``weights`` and
``ghost_neumann`` reuse the stencil and the transfers. The file is separate because
these functions are pure tensor functions of the positions and the fields. They need no
manager or solver.
"""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.utils.tensor import dtype_eps, dtype_tiny

if TYPE_CHECKING:
    from neurde.config.common.obstacles import ContinuumIBMSpec
    from neurde.ibm.mls import MlsStencil
from neurde.ibm.delta import (
    DeltaKernel,
    get_delta_kernel,
)


def _stencil_1d(x: Tensor, kernel: DeltaKernel) -> tuple[Tensor, Tensor]:
    """
    Return the base index and the offsets of the ``kernel`` stencil about ``x``.

    The base is ``ceil(x - support)``. The nodes ``base .. base+width-1`` then cover the
    nonzero support.

    Args:
        x: The marker coordinates along one axis, shape ``(N,)``.
        kernel: The delta kernel.

    Returns:
        The integer base index, shape ``(N,)``, and the offsets ``x - (base + k)`` for
        ``k = 0 .. width-1``, shape ``(N, width)``.
    """
    base = torch.ceil(x - kernel.support).to(dtype=torch.int64)
    nodes = base.to(dtype=x.dtype).unsqueeze(-1) + torch.arange(
        kernel.stencil_width, device=x.device, dtype=x.dtype
    )
    return base, x.unsqueeze(-1) - nodes


def axis_weights(
    positions: Tensor,
    kernel: DeltaKernel | str | None = None,
) -> tuple[list[Tensor], list[Tensor]]:
    """
    Return the base indices and the kernel weights of each axis for the markers.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        kernel: The delta kernel, its name, or ``None`` for the default.

    Returns:
        A tuple of two lists with one entry per axis. The first holds the integer base
        indices, shape ``(N,)``. The second holds the kernel weights, shape ``(N, W)``
        with ``W`` the stencil width.

    Raises:
        ValueError: If ``positions`` is not 2D or has no axis.
    """
    k = get_delta_kernel(kernel)
    if positions.ndim != 2:
        raise ValueError(f"positions must be (N, D), got {tuple(positions.shape)}")
    dim = positions.shape[-1]
    if dim < 1:
        raise ValueError(f"positions last dim must be >= 1, got {dim}")
    bases: list[Tensor] = []
    weights: list[Tensor] = []
    for d in range(dim):
        base, offsets = _stencil_1d(positions[:, d], k)
        bases.append(base)
        weights.append(k.phi(offsets))
    return bases, weights


def onesided_mask(
    *,
    bases: list[Tensor],
    combo: tuple[int, ...],
    positions: Tensor,
    normals: Tensor,
    side: str = "fluid",
) -> Tensor:
    """
    Select the stencil nodes of one combination that lie on the kept half-space.

    The normal ``n`` points from the solid into the fluid (outward for a box or a radial
    direction). The function uses unwrapped integer nodes, so a periodic wrap does not
    flip the half-space. A marker on the plane of a node counts as on it within the
    roundoff of the marker coordinates.

    - ``side="fluid"`` keeps ``(x_unwrapped - X) · n ≥ 0``. This is the default
      one-sided transfer.
    - ``side="solid"`` keeps ``(x_unwrapped - X) · n ≤ 0``. This is the FODIBM interior
      support [@Mao2026].

    Args:
        bases: The integer base index of each axis, from ``axis_weights``.
        combo: The stencil offset ``j`` along each axis, in ``0 .. width-1``.
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        normals: The outward unit normals of the markers, shape ``(N, D)``.
        side: The half-space to keep, ``fluid`` or ``solid``.

    Returns:
        A boolean mask of shape ``(N,)``.

    Raises:
        ValueError: If ``side`` is not ``fluid`` or ``solid``.
    """
    mode = side.lower()
    if mode not in ("fluid", "solid"):
        raise ValueError(f"onesided side must be fluid | solid, got {side!r}")
    dtype = positions.dtype
    device = positions.device
    n_mark = positions.shape[0]
    signed = torch.zeros(n_mark, device=device, dtype=dtype)
    for d, j in enumerate(combo):
        # Unwrapped lattice index (may lie outside [0, N)).
        x_d = (bases[d] + j).to(dtype=dtype)
        signed = signed + (x_d - positions[:, d]) * normals[:, d]
    # A marker on the plane of a stencil node is on it to the roundoff of its coordinate.
    tolerance = dtype_eps(dtype) * torch.linalg.vector_norm(positions, ord=torch.inf)
    if mode == "fluid":
        return signed >= -tolerance
    return signed <= tolerance


def build_separable_stencil_stack(
    positions: Tensor,
    spatial: tuple[int, ...],
    *,
    kernel: DeltaKernel,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    normalize_onesided: bool = False,
) -> tuple[Tensor, Tensor]:
    """
    Build the separable delta stencil of the markers: wrapped indices and weights.

    With ``onesided`` and ``normalize_onesided``, each marker row is divided by its
    half-space weight sum. This is the interpolate path. The spread uses the raw weights
    times ``Δs``.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        spatial: The grid size along each axis. Indices wrap periodically on it.
        kernel: The delta kernel.
        onesided: Whether the stencil keeps one half-space of each marker.
        onesided_side: The half-space that a one-sided stencil keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers, shape ``(N, D)``. A one-sided
            stencil needs them.
        normalize_onesided: Whether to divide each marker row by its weight sum when
            ``onesided`` is true.

    Returns:
        The wrapped lattice indices, shape ``(N, K, D)``, and the weights, shape
        ``(N, K)``. ``K`` is the stencil width to the power ``D``.

    Raises:
        ValueError: If ``onesided`` is true and ``normals`` is ``None``.
    """
    dim = len(spatial)
    width = kernel.stencil_width
    n_mark = positions.shape[0]
    device = positions.device
    dtype = positions.dtype
    bases, axis_w = axis_weights(positions, kernel)
    combos = list(product(range(width), repeat=dim))
    k_max = len(combos)
    idx_stack = torch.zeros(n_mark, k_max, dim, device=device, dtype=torch.int64)
    w_stack = torch.ones(n_mark, k_max, device=device, dtype=dtype)
    for ci, combo in enumerate(combos):
        w = torch.ones(n_mark, device=device, dtype=dtype)
        for d, j in enumerate(combo):
            idx_stack[:, ci, d] = torch.remainder(bases[d] + j, spatial[d])
            w = w * axis_w[d][:, j]
        if onesided:
            if normals is None:
                raise ValueError("onesided transfer requires marker normals")
            w = w * onesided_mask(
                bases=bases,
                combo=combo,
                positions=positions,
                normals=normals,
                side=onesided_side,
            ).to(dtype=dtype)
        w_stack[:, ci] = w
    if onesided and normalize_onesided:
        floor = positions.new_tensor(dtype_eps(positions))
        w_stack = w_stack / torch.maximum(w_stack.sum(dim=-1, keepdim=True), floor)
    return idx_stack, w_stack


def _flat_spatial_index(idx: Tensor, spatial_grid: tuple[int, ...]) -> Tensor:
    """Linear index for C-order ``(*spatial)`` from ``idx (..., D)``."""
    dim = len(spatial_grid)
    if dim == 2:
        ny = spatial_grid[1]
        return idx[..., 0].to(torch.int64) * ny + idx[..., 1].to(torch.int64)
    if dim == 3:
        ny, nz = spatial_grid[1], spatial_grid[2]
        return (
            idx[..., 0].to(torch.int64) * (ny * nz)
            + idx[..., 1].to(torch.int64) * nz
            + idx[..., 2].to(torch.int64)
        )
    raise NotImplementedError(f"flat index supports 2D/3D, got D={dim}")


def gather_stencil_samples(field: Tensor, idx_stack: Tensor) -> Tensor:
    """
    Sample a field at the stencil indices of the markers.

    Args:
        field: The Eulerian field, shape ``(B, C, *spatial)``.
        idx_stack: The wrapped stencil indices, shape ``(N, K, D)``.

    Returns:
        The samples, shape ``(B, C, N, K)``.

    Raises:
        NotImplementedError: If the field is not 2D or 3D in space.
    """
    dim = field.ndim - 2
    if dim == 2:
        return field[:, :, idx_stack[..., 0], idx_stack[..., 1]]
    if dim == 3:
        return field[:, :, idx_stack[..., 0], idx_stack[..., 1], idx_stack[..., 2]]
    raise NotImplementedError(f"gather supports 2D/3D fields, got D={dim}")


def marker_weight_sums(
    positions: Tensor,
    *,
    kernel: DeltaKernel,
    onesided: bool,
    normals: Tensor | None,
    onesided_side: str = "fluid",
) -> Tensor:
    """
    Sum the kernel weights of each marker over its stencil.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        kernel: The delta kernel.
        onesided: Whether the sum keeps one half-space of each marker.
        normals: The outward unit normals of the markers, shape ``(N, D)``. A one-sided
            sum needs them.
        onesided_side: The half-space that a one-sided sum keeps, ``fluid`` or
            ``solid``.

    Returns:
        The weight sum of each marker, shape ``(N,)``.
    """
    spatial = (1,) * positions.shape[-1]
    _, w_stack = build_separable_stencil_stack(
        positions,
        spatial,
        kernel=kernel,
        onesided=onesided,
        normals=normals,
        onesided_side=onesided_side,
        normalize_onesided=False,
    )
    return w_stack.sum(dim=-1)


def interpolate_at_markers(
    field: Tensor,
    positions: Tensor,
    *,
    kernel: DeltaKernel | str | None = None,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """
    Interpolate an Eulerian field to the markers.

    The kernel is a separable product in ``D`` dimensions, with ``D = field.ndim - 2``
    equal to ``positions.shape[-1]``.

    When ``onesided`` is true, only the stencil nodes on the chosen half-space
    contribute. The function renormalizes the weights of each marker so that
    ``Σ w = 1``. ``onesided_side="fluid"`` keeps ``(x - X) · n ≥ 0``. ``"solid"`` keeps
    the interior half-space (fully one-sided, FODIBM).

    When ``mls_stencil`` is set (the one-sided MLS of [@Bale2021]), the function ignores
    the Peskin product and uses the precomputed shape functions. Then ``kernel`` only
    sizes the MLS window when the stencil is built.

    Args:
        field: The Eulerian field, shape ``(B, C, *spatial)``.
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        kernel: The delta kernel, its name, or ``None`` for the default.
        onesided: Whether the transfer keeps one half-space of each marker.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers (solid to fluid), shape
            ``(N, D)``. A one-sided transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        The values at the markers, shape ``(B, C, N)``.

    Raises:
        ValueError: If ``field`` has fewer than 3 dimensions, if ``positions`` does not
            have shape ``(N, D)``, if ``onesided`` is true and ``normals`` is missing,
            or if ``normals`` does not match ``positions``.
    """
    if mls_stencil is not None:
        from neurde.ibm.mls import (
            interpolate_mls,
        )

        return interpolate_mls(field, mls_stencil)

    k = get_delta_kernel(kernel)
    if field.ndim < 3:
        raise ValueError(f"field must be (B, C, *spatial), got ndim={field.ndim}")
    dim = field.ndim - 2
    if positions.ndim != 2 or positions.shape[-1] != dim:
        raise ValueError(
            f"positions must be (N, {dim}) for this field, got {tuple(positions.shape)}"
        )
    if onesided:
        if normals is None:
            raise ValueError("interpolate onesided=True requires normals (N, D)")
        if normals.shape != positions.shape:
            raise ValueError(
                f"normals must match positions {tuple(positions.shape)}, "
                f"got {tuple(normals.shape)}"
            )

    spatial = tuple(field.shape[2:])
    n_mark = positions.shape[0]
    k_max: int

    idx_stack, w_stack = build_separable_stencil_stack(
        positions,
        spatial,
        kernel=k,
        onesided=onesided,
        onesided_side=onesided_side,
        normals=normals,
        normalize_onesided=onesided,
    )
    k_max = w_stack.shape[1]
    vals = gather_stencil_samples(field, idx_stack)
    return (vals * w_stack.view(1, 1, n_mark, k_max)).sum(dim=-1)


def spread_from_markers(
    marker_values: Tensor,
    positions: Tensor,
    delta_s: Tensor,
    *,
    spatial_grid: tuple[int, ...],
    batch: int = 1,
    kernel: DeltaKernel | str | None = None,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """
    Spread the marker values to the Eulerian grid.

    The spread is ``f(x) += Σ_k v_k δ(x-X_k) Δs_k`` with a separable product kernel.
    ``Δs`` is the arc length in 2D and the surface area element in 3D. A one-sided
    spread renormalizes the weights of each marker to sum to 1 before it applies ``Δs``.

    ``onesided``, ``onesided_side`` and ``mls_stencil`` act as in
    :func:`interpolate_at_markers`.

    Args:
        marker_values: The values on the markers, shape ``(B, C, N)``.
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        delta_s: The weight ``Δs`` of each marker, shape ``(N,)``.
        spatial_grid: The periodic Eulerian grid ``(nx[, ny[, nz]])``.
        batch: The batch size of the result. The default is 1.
        kernel: The delta kernel, its name, or ``None`` for the default.
        onesided: Whether the transfer keeps one half-space of each marker.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers (solid to fluid), shape
            ``(N, D)``. A one-sided transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        The spread field, shape ``(batch, C, *spatial_grid)``.

    Raises:
        ValueError: If ``marker_values`` is not rank 3, if ``positions`` does not have
            shape ``(N, D)``, if ``onesided`` is true and ``normals`` is missing, or if
            ``normals`` does not match ``positions``.
    """
    if mls_stencil is not None:
        from neurde.ibm.mls import (
            spread_mls,
        )

        return spread_mls(
            marker_values,
            delta_s,
            mls_stencil,
            spatial_grid=spatial_grid,
            batch=batch,
        )

    k = get_delta_kernel(kernel)
    if marker_values.ndim != 3:
        raise ValueError(
            f"marker_values must be (B, C, N), got {tuple(marker_values.shape)}"
        )
    dim = len(spatial_grid)
    if positions.ndim != 2 or positions.shape[-1] != dim:
        raise ValueError(
            f"positions must be (N, {dim}) for spatial_grid={spatial_grid}, "
            f"got {tuple(positions.shape)}"
        )
    if onesided:
        if normals is None:
            raise ValueError("spread onesided=True requires normals (N, D)")
        if normals.shape != positions.shape:
            raise ValueError(
                f"normals must match positions {tuple(positions.shape)}, "
                f"got {tuple(normals.shape)}"
            )
    device = marker_values.device
    dtype = marker_values.dtype
    channels = marker_values.shape[1]
    n_mark = positions.shape[0]
    out = torch.zeros(batch, channels, *spatial_grid, device=device, dtype=dtype)

    idx_stack, w_stack = build_separable_stencil_stack(
        positions,
        spatial_grid,
        kernel=k,
        onesided=onesided,
        onesided_side=onesided_side,
        normals=normals,
        normalize_onesided=False,
    )
    if onesided:
        floor = marker_values.new_tensor(dtype_eps(marker_values))
        w_sum = torch.maximum(w_stack.sum(dim=-1, keepdim=True), floor)
        w_stack = w_stack / w_sum

    k_max = w_stack.shape[1]
    ds = delta_s.to(dtype=dtype).reshape(n_mark, 1)
    w_stack = w_stack * ds
    contrib = marker_values.unsqueeze(-1) * w_stack.view(1, 1, n_mark, k_max)
    flat = _flat_spatial_index(idx_stack, spatial_grid).reshape(1, 1, -1)
    flat = flat.expand(batch, channels, -1)
    out_flat = out.reshape(batch, channels, -1)
    out_flat.scatter_add_(2, flat, contrib.reshape(batch, channels, -1))
    return out


def effective_boundary_positions(
    positions: Tensor,
    *,
    kernel: DeltaKernel | str | None = None,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """
    Return the effective boundary centroids ``X*`` under the transfer stencil.

    For one-sided solid support, [@Mao2026, Eq. 25] gives
    ``X*_l = Σ_{Ω'} φ_l x_i δ(x_i−X_l) Δx^D``. The centroids shift inward of the
    geometric markers. The weights are those of :func:`interpolate_at_markers` applied
    to the coordinate field.

    FODIBM-R uses the Peskin one-sided solid transfer, so the function rejects an MLS
    stencil.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        kernel: The delta kernel, its name, or ``None`` for the default.
        onesided: Whether the transfer keeps one half-space of each marker.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers (solid to fluid), shape
            ``(N, D)``. A one-sided transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        The centroids, shape ``(N, D)``.

    Raises:
        ValueError: If ``mls_stencil`` is given, if ``positions`` is not 2D, or if
            ``onesided`` is true and ``normals`` is missing.
    """
    if mls_stencil is not None:
        raise ValueError(
            "effective_boundary_positions does not support MLS stencils; "
            "use ibm.transfer: onesided_solid with target_reconstruction"
        )
    if positions.ndim != 2:
        raise ValueError(f"positions must be (N, D), got {tuple(positions.shape)}")
    dim = positions.shape[-1]
    n_mark = positions.shape[0]
    # Build a (1, D, *bbox) identity coordinate field large enough is wasteful;
    # evaluate the centroid with the same stencil loop as weight sums.
    k = get_delta_kernel(kernel)
    width = k.stencil_width
    device = positions.device
    dtype = positions.dtype
    bases, axis_w = axis_weights(positions, k)
    w_sum = marker_weight_sums(
        positions,
        kernel=k,
        onesided=onesided,
        normals=normals,
        onesided_side=onesided_side,
    )
    floor = positions.new_tensor(dtype_eps(positions))
    denom = torch.maximum(w_sum, floor)
    out = torch.zeros(n_mark, dim, device=device, dtype=dtype)
    for combo in product(range(width), repeat=dim):
        w = torch.ones(n_mark, device=device, dtype=dtype)
        node = torch.empty(n_mark, dim, device=device, dtype=dtype)
        for d, j in enumerate(combo):
            w = w * axis_w[d][:, j]
            node[:, d] = (bases[d] + j).to(dtype=dtype)
        if onesided:
            if normals is None:
                raise ValueError("effective_boundary_positions onesided needs normals")
            w = w * onesided_mask(
                bases=bases,
                combo=combo,
                positions=positions,
                normals=normals,
                side=onesided_side,
            ).to(dtype=dtype)
        out = out + (w / denom).unsqueeze(-1) * node
    return out


def reconstruct_dirichlet_targets(
    m_boundary: Tensor,
    m_projection: Tensor,
    *,
    d_bv: Tensor,
    d_pb: float | Tensor,
) -> Tensor:
    """
    Reconstruct the target values at the effective boundary (FODIBM-R).

    [@Mao2026, Eqs. 26-27] use a virtual point ``V`` at the inward-shifted ``X*``, the geometric boundary ``B`` and the fluid projection ``P``::

        M^{Vt} = M^{Bt} - (d_BV / d_PB) (M^{P*} - M^{Bt})

    Args:
        m_boundary: The values ``M^{Bt}`` at the geometric boundary, shape
            ``(B, C, N)``.
        m_projection: The values ``M^{P*}`` at the fluid projection, shape
            ``(B, C, N)``.
        d_bv: The distance ``d_BV`` from the boundary to the virtual point, shape
            ``(N,)``.
        d_pb: The distance ``d_PB`` from the projection to the boundary. A scalar or a
            tensor of shape ``(N,)``. A floor of ``dtype_eps`` bounds it from below.

    Returns:
        The reconstructed targets ``M^{Vt}``, shape ``(B, C, N)``.

    Raises:
        ValueError: If the shapes of ``m_boundary`` and ``m_projection`` differ, if
            ``d_bv`` is not of shape ``(N,)``, or if ``d_pb`` does not broadcast to
            ``(N,)``.
    """
    if m_boundary.shape != m_projection.shape:
        raise ValueError(
            "m_boundary and m_projection shapes must match, got "
            f"{tuple(m_boundary.shape)} vs {tuple(m_projection.shape)}"
        )
    n_mark = m_boundary.shape[-1]
    if d_bv.ndim != 1 or d_bv.shape[0] != n_mark:
        raise ValueError(f"d_bv must be (N,) with N={n_mark}, got {tuple(d_bv.shape)}")
    pb = (
        d_bv.new_full((n_mark,), float(d_pb))
        if not isinstance(d_pb, Tensor)
        else d_pb.to(dtype=d_bv.dtype, device=d_bv.device)
    )
    if pb.ndim != 1 or pb.shape[0] != n_mark:
        raise ValueError(f"d_pb must broadcast to (N,), got {tuple(pb.shape)}")
    floor = d_bv.new_tensor(dtype_eps(d_bv))
    ratio = (d_bv / torch.maximum(pb, floor)).view(1, 1, n_mark)
    return m_boundary - ratio * (m_projection - m_boundary)


def solid_inward_shift(
    positions: Tensor,
    effective: Tensor,
    normals: Tensor,
) -> Tensor:
    """
    Return the inward distance ``d_BV = - (X* - X_B) · n`` of the effective boundary.

    The normal ``n`` is outward (solid to fluid). For solid-side FODIBM, ``X*`` lies
    inside the obstacle, so ``(X* - X_B) · n ≤ 0``. The function clamps the distance to
    be at least 0.

    Args:
        positions: The geometric boundary points ``X_B``, shape ``(N, D)``.
        effective: The effective boundary points ``X*``, shape ``(N, D)``.
        normals: The outward unit normals, shape ``(N, D)``.

    Returns:
        The distance of each marker, shape ``(N,)``.
    """
    disp = effective - positions
    return (-(disp * normals).sum(dim=-1)).clamp(min=0.0)


def direct_forcing_lagrangian(
    u_desired: Tensor,
    u_interpolated: Tensor,
    density_interpolated: Tensor,
    *,
    dt: float = 1.0,
    stiffness: float = 1.0,
) -> Tensor:
    """
    Return the direct-forcing Lagrangian force density ``Λ = κ ρ (u_d - u_ib) / Δt``.

    Here ``stiffness`` is the full gain. It is often ``κ·ω`` with the acceleration
    ``ω``.

    Args:
        u_desired: The desired marker velocity ``u_d``, shape ``(B, D, N)``.
        u_interpolated: The fluid velocity ``u_ib`` interpolated to the markers, shape
            ``(B, D, N)``.
        density_interpolated: The fluid density ``ρ`` interpolated to the markers, shape
            ``(B, 1, N)``. A floor of ``dtype_tiny`` bounds it from below.
        dt: The time step ``Δt``. The default is 1.
        stiffness: The full gain. The default is 1.

    Returns:
        The force density, shape ``(B, D, N)``.
    """
    rho = torch.maximum(
        density_interpolated,
        density_interpolated.new_tensor(dtype_tiny(density_interpolated)),
    )
    return stiffness * rho * (u_desired - u_interpolated) / dt


def resolve_acceleration(
    kernel: DeltaKernel | str | None,
    acceleration: float | str | None = 1.0,
) -> float:
    """
    Resolve the Richardson acceleration ``ω``.

    The default 1 is unaccelerated direct forcing, a safe default for high-Ma
    compressible IBM. ``"auto"`` gives ``1/C_s`` of the kernel (error factor
    [@Gsell2021; @Suzuki2025]). ``None`` counts as 1.

    Args:
        kernel: The delta kernel, its name, or ``None`` for the default. It sets ``C_s``
            for ``"auto"``.
        acceleration: A number, ``"auto"`` or ``None``. The comparison with ``"auto"``
            ignores case.

    Returns:
        The acceleration ``ω``.
    """
    if acceleration is None:
        return 1.0
    if isinstance(acceleration, str) and acceleration.lower() == "auto":
        return get_delta_kernel(kernel).omega_opt
    return float(acceleration)


def force_gain(spec: ContinuumIBMSpec) -> float:
    """
    Return the gain ``stiffness * ω`` of the direct-force residuals of an obstacle.

    Args:
        spec: The ``ibm`` options of the obstacle.

    Returns:
        The product of ``spec.stiffness`` and the acceleration from ``spec.delta`` and
        ``spec.acceleration``.
    """
    return spec.stiffness * resolve_acceleration(spec.delta, spec.acceleration)


def multi_direct_surface_force(
    velocity: Tensor,
    density: Tensor,
    positions: Tensor,
    delta_s: Tensor,
    u_desired: Tensor,
    *,
    kernel: DeltaKernel | str | None = None,
    stiffness: float = 1.0,
    acceleration: float | str | None = 1.0,
    force_iterations: int = 1,
    dt: float = 1.0,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Compute the accelerated multi-direct-forcing on the surface markers.

    The function runs a Richardson iteration on the diffuse direct-force system (the formulations that [@Suzuki2025] reviews)::

        Λ ← Λ + ω κ ρ (u_d − u_ℓ) / Δt
        u_ℓ = u* + (Δt / ρ) S(Λ)     (provisional; from the unforced field)

    The default ``acceleration=1.0`` is single-shot unaccelerated direct forcing. Pass
    ``acceleration="auto"`` for ``ω = 1/C_s``. ``force_iterations > 1`` enables the
    multi-direct residuals.

    Args:
        velocity: The unforced fluid velocity ``u*``, shape ``(B, D, *spatial)``.
        density: The fluid density ``ρ``, shape ``(B, 1, *spatial)``.
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        delta_s: The weight ``Δs`` of each marker, shape ``(N,)``.
        u_desired: The desired marker velocity ``u_d``, shape ``(B, D, N)``.
        kernel: The delta kernel, its name, or ``None`` for the default.
        stiffness: The gain ``κ``. The default is 1.
        acceleration: The acceleration ``ω``, a number, ``"auto"`` or ``None``. See
            :func:`resolve_acceleration`.
        force_iterations: The number of residual iterations. It must be at least 1.
        dt: The time step ``Δt``. The default is 1.
        onesided: Whether the transfer keeps one half-space of each marker.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers (solid to fluid), shape
            ``(N, D)``. A one-sided transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        A tuple of three tensors. The first is the Eulerian force, shape
        ``(B, D, *spatial)``. The second is the Lagrangian force density ``Λ``, shape
        ``(B, D, N)``. The third is the velocity interpolated to the markers in the last
        iteration, before that iteration adds its residual, shape ``(B, D, N)``.

    Raises:
        ValueError: If ``force_iterations`` is below 1.
    """
    k = get_delta_kernel(kernel)
    n_iter = force_iterations
    if n_iter < 1:
        raise ValueError(f"force_iterations must be >= 1, got {n_iter}")
    gain = stiffness * resolve_acceleration(k, acceleration)
    batch = velocity.shape[0]
    dim = velocity.shape[1]
    n_mark = positions.shape[0]
    spatial = tuple(velocity.shape[2:])
    device = velocity.device
    dtype = velocity.dtype
    xfer = {
        "onesided": onesided,
        "onesided_side": onesided_side,
        "normals": normals,
        "mls_stencil": mls_stencil,
    }

    lam = torch.zeros(batch, dim, n_mark, device=device, dtype=dtype)
    u_field = velocity
    u_ib = interpolate_at_markers(u_field, positions, kernel=k, **xfer)
    rho_ib = interpolate_at_markers(density, positions, kernel=k, **xfer)

    for ell in range(n_iter):
        if ell > 0:
            force_tmp = spread_from_markers(
                lam,
                positions,
                delta_s,
                spatial_grid=spatial,
                batch=batch,
                kernel=k,
                **xfer,
            )
            rho = torch.maximum(density, density.new_tensor(dtype_tiny(density)))
            u_field = velocity + (dt * force_tmp / rho)
            u_ib = interpolate_at_markers(u_field, positions, kernel=k, **xfer)
            rho_ib = interpolate_at_markers(density, positions, kernel=k, **xfer)
        lam = lam + direct_forcing_lagrangian(
            u_desired,
            u_ib,
            rho_ib,
            dt=dt,
            stiffness=gain,
        )

    force = spread_from_markers(
        lam,
        positions,
        delta_s,
        spatial_grid=spatial,
        batch=batch,
        kernel=k,
        **xfer,
    )
    return force, lam, u_ib
