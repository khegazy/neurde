# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Lagrangian quadrature weights of the continuum IBM spreading.

``calibrate_lagrangian_weights`` computes one weight ``W`` for each marker.
``reciprocity_matrix`` and ``sprint_error`` build and check the reciprocity condition
behind the weights.

``ibm.manager`` calls the calibration when it places markers. The weights call the
interpolation and the spreading of ``forcing`` and the stencil of ``mls``. The file is
separate because the calibration is a pure function of the marker positions that the
manager only calls.

Uncalibrated spreading uses the geometric marker spacing ``Δs``. Reciprocity of
interpolation and spreading instead needs a calibrated weight ``W`` so that
``I[S(φ)] ≈ φ`` on the marker set. This gives force conservation and a reduced leak.

For a constant Lagrangian field, the discrete reciprocity condition is the linear system ``A W = 1`` with::

    A_{lk} = Σ_j δ(x_j - X_k) δ(x_j - X_l)

The condition is from Pinelli et al. and [@Cheylan2023], and [@Lerogeron2025] uses it.
Its solution drives the SPRINT residual ``|1 - I[S(1)]|`` to roundoff. Two cheaper
approximations exist:

- ``row_sum``: the Jacobi or analytical weight ([@Cheylan2023]) ``W_l = 1 / (A 1)_l``.
- ``diagonal``: the local weight ([@Gsell2019]) ``W_k = 1 / Σ_j δ(x_j - X_k)²``.

References:
- [@Gsell2019]: the ``diagonal`` weight.
- [@Cheylan2023]: the ``row_sum`` weight.
- [@Lerogeron2025]: the reciprocity condition and the SPRINT residual.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import torch
from torch import Tensor

from neurde.ibm.delta import (
    DeltaKernel,
    get_delta_kernel,
)
from neurde.ibm.forcing import (
    axis_weights,
    interpolate_at_markers,
    marker_weight_sums,
    onesided_mask,
    spread_from_markers,
)
from neurde.ibm.mls import MlsStencil
from neurde.utils.tensor import dtype_eps


def _xfer_kwargs(
    *,
    onesided: bool,
    normals: Tensor | None,
    mls_stencil: MlsStencil | None,
    onesided_side: str = "fluid",
) -> dict[str, Any]:
    return {
        "onesided": onesided,
        "onesided_side": onesided_side,
        "normals": normals,
        "mls_stencil": mls_stencil,
    }


def _diagonal_denom(
    positions: Tensor,
    kernel: DeltaKernel | str | None = None,
    *,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """Per-marker ``Σ_j δ(x_j - X_k)²`` (Gsell diagonal kernel sum)."""
    if mls_stencil is not None:
        # Σ ψ² over MLS neighbors.
        w = mls_stencil.weights
        m = mls_stencil.mask.to(dtype=w.dtype)
        return (w * w * m).sum(dim=-1)

    k = get_delta_kernel(kernel)
    if positions.ndim != 2 or positions.shape[-1] < 1:
        raise ValueError(f"positions must be (N, D), got {tuple(positions.shape)}")
    dim = positions.shape[-1]
    bases, axis_w = axis_weights(positions, k)
    n_mark = positions.shape[0]
    width = k.stencil_width
    denom = torch.zeros(n_mark, device=positions.device, dtype=positions.dtype)
    w_sum = (
        marker_weight_sums(
            positions,
            kernel=k,
            onesided=True,
            normals=normals,
            onesided_side=onesided_side,
        )
        if onesided
        else None
    )
    floor = positions.new_tensor(dtype_eps(positions))
    for combo in product(range(width), repeat=dim):
        w = torch.ones(n_mark, device=positions.device, dtype=positions.dtype)
        for d, j in enumerate(combo):
            w = w * axis_w[d][:, j]
        if onesided:
            assert normals is not None and w_sum is not None
            w = w * onesided_mask(
                bases=bases,
                combo=combo,
                positions=positions,
                normals=normals,
                side=onesided_side,
            ).to(dtype=positions.dtype)
            w = w / torch.maximum(w_sum, floor)
        denom = denom + w * w
    return denom


def reciprocity_matrix(
    positions: Tensor,
    *,
    spatial_grid: tuple[int, ...],
    kernel: DeltaKernel | str | None = None,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """
    Build the dense reciprocity matrix ``A`` with ``A_{lk} = I[S(e_k)]_l``.

    Column ``k`` is the interpolation of the spreading of the unit marker ``k``, with
    unit weights.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        spatial_grid: The periodic Eulerian grid ``(nx[, ny[, nz]])``.
        kernel: The delta kernel, its name, or ``None`` for the default. It must match
            the interpolation and the spreading.
        onesided: Whether the transfer uses a half-space of each marker.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers, shape ``(N, D)``. A one-sided
            transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        The matrix, shape ``(N, N)``.
    """
    k = get_delta_kernel(kernel)
    n_mark = positions.shape[0]
    device = positions.device
    dtype = positions.dtype
    A = torch.zeros(n_mark, n_mark, device=device, dtype=dtype)
    unit_ds = torch.ones(n_mark, device=device, dtype=dtype)
    xfer = _xfer_kwargs(
        onesided=onesided,
        onesided_side=onesided_side,
        normals=normals,
        mls_stencil=mls_stencil,
    )
    for j in range(n_mark):
        marker = torch.zeros(1, 1, n_mark, device=device, dtype=dtype)
        marker[0, 0, j] = 1.0
        field = spread_from_markers(
            marker,
            positions,
            unit_ds,
            spatial_grid=spatial_grid,
            batch=1,
            kernel=k,
            **xfer,
        )
        A[:, j] = interpolate_at_markers(field, positions, kernel=k, **xfer).reshape(
            n_mark
        )
    return A


def calibrate_lagrangian_weights(
    positions: Tensor,
    *,
    spatial_grid: tuple[int, ...],
    method: str = "reciprocal",
    geometric_delta_s: Tensor | None = None,
    kernel: DeltaKernel | str | None = None,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """
    Calibrate the spreading weight ``W`` of each marker.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        spatial_grid: The periodic Eulerian grid ``(nx[, ny[, nz]])``. It is the grid of
            the force assembly.
        method: The calibration, matched without regard to case. ``reciprocal`` solves
            ``A W = 1``, which gives exact reciprocity for a constant ``φ``. ``row_sum``
            is the Jacobi weight of Cheylan, ``W = 1 / (A 1)``. ``diagonal`` is the
            local weight of Gsell, ``1/Σ δ²``. ``none``, ``off`` and ``false`` return
            ``geometric_delta_s``, or ones when it is ``None``.
        geometric_delta_s: The geometric spacing ``Δs``, shape ``(N,)``. Only
            ``method="none"`` reads it.
        kernel: The delta kernel or MLS window, its name, or ``None`` for the default.
            It must match the interpolation and the spreading.
        onesided: Whether the transfer uses a half-space of each marker. It must match
            the force assembly.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers, shape ``(N, D)``. A one-sided
            transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        The weights, shape ``(N,)``.

    Raises:
        RuntimeError: If ``method`` is ``reciprocal`` and the reciprocity matrix is
            singular or ill-conditioned. Markers that are too dense usually cause this,
            because the IBM prefers ``s/Δx`` between 0.8 and 1.2.
        ValueError: If ``method`` is not one of the methods above.
    """
    k = get_delta_kernel(kernel)
    n_mark = positions.shape[0]
    device = positions.device
    dtype = positions.dtype
    method = method.lower()
    xfer = _xfer_kwargs(
        onesided=onesided,
        onesided_side=onesided_side,
        normals=normals,
        mls_stencil=mls_stencil,
    )

    if method in ("none", "off", "false"):
        if geometric_delta_s is None:
            return torch.ones(n_mark, device=device, dtype=dtype)
        return geometric_delta_s.to(device=device, dtype=dtype).reshape(n_mark)

    floor = positions.new_tensor(dtype_eps(positions))

    if method == "diagonal":
        denom = _diagonal_denom(
            positions,
            k,
            onesided=onesided,
            onesided_side=onesided_side,
            normals=normals,
            mls_stencil=mls_stencil,
        )
        return 1.0 / torch.maximum(denom, floor)

    if method == "row_sum":
        ones = torch.ones(1, 1, n_mark, device=device, dtype=dtype)
        unit = torch.ones(n_mark, device=device, dtype=dtype)
        field = spread_from_markers(
            ones,
            positions,
            unit,
            spatial_grid=spatial_grid,
            batch=1,
            kernel=k,
            **xfer,
        )
        denom = interpolate_at_markers(field, positions, kernel=k, **xfer).reshape(
            n_mark
        )
        return 1.0 / torch.maximum(denom, floor)

    if method == "reciprocal":
        if n_mark == 0:
            return torch.zeros(0, device=device, dtype=dtype)
        A = reciprocity_matrix(
            positions,
            spatial_grid=spatial_grid,
            kernel=k,
            onesided=onesided,
            onesided_side=onesided_side,
            normals=normals,
            mls_stencil=mls_stencil,
        )
        rhs = torch.ones(n_mark, device=device, dtype=dtype)
        try:
            return torch.linalg.solve(A, rhs)
        except RuntimeError as exc:
            raise RuntimeError(
                "Lagrangian weight calibration failed: reciprocity matrix A is "
                "singular or ill-conditioned. Usually markers are too dense "
                "(near-duplicates / marker_spacing ≪ 1 lattice unit); IBM "
                "prefers s/Δx ~ 0.8–1.2. Increase marker_spacing, or use "
                "weight_calibration: row_sum | diagonal | none."
            ) from exc

    raise ValueError(
        f"unknown weight calibration method {method!r}; "
        "use none | reciprocal | row_sum | diagonal"
    )


def sprint_error(
    positions: Tensor,
    weights: Tensor,
    *,
    spatial_grid: tuple[int, ...],
    kernel: DeltaKernel | str | None = None,
    onesided: bool = False,
    onesided_side: str = "fluid",
    normals: Tensor | None = None,
    mls_stencil: MlsStencil | None = None,
) -> Tensor:
    """
    Return the SPRINT residual ``|1 - I[S(1)]|`` of each marker.

    The spreading uses the weights ``W``. [@Lerogeron2025] reports ``ε < 10^{-4}`` after
    calibration on fixed solids. The dense ``reciprocal`` solve reaches roundoff for
    well-spaced markers.

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        weights: The spreading weights ``W``, shape ``(N,)``.
        spatial_grid: The periodic Eulerian grid ``(nx[, ny[, nz]])``.
        kernel: The delta kernel, its name, or ``None`` for the default.
        onesided: Whether the transfer uses a half-space of each marker.
        onesided_side: The half-space that a one-sided transfer keeps, ``fluid`` or
            ``solid``.
        normals: The outward unit normals of the markers, shape ``(N, D)``. A one-sided
            transfer needs them.
        mls_stencil: The one-sided MLS stencil. When given, it replaces the product
            kernel.

    Returns:
        The residual of each marker, shape ``(N,)``.
    """
    k = get_delta_kernel(kernel)
    n_mark = positions.shape[0]
    ones = torch.ones(1, 1, n_mark, device=positions.device, dtype=positions.dtype)
    xfer = _xfer_kwargs(
        onesided=onesided,
        onesided_side=onesided_side,
        normals=normals,
        mls_stencil=mls_stencil,
    )
    field = spread_from_markers(
        ones,
        positions,
        weights,
        spatial_grid=spatial_grid,
        batch=1,
        kernel=k,
        **xfer,
    )
    recovered = interpolate_at_markers(field, positions, kernel=k, **xfer).reshape(
        n_mark
    )
    return (recovered - 1.0).abs()
