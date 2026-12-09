# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flow sensors that the shock-viscosity models switch on.

A sensor is a field computed from the macroscopic fields around a cell. It is large at a
discontinuity and near zero in smooth flow. Fields have shape ``(B, C, *spatial)``, in the
solver's units. A derivative runs over the cell *spacings*, one per axis, with ``1`` on the
lattice.

*periodic* says which axes wrap, one flag per spatial axis. A periodic seam is an interior face
of the box, and a cell beside it reads the cell on the other side. Past an open face a cell reads
its own value. There a first derivative is one-sided
(:func:`~neurde.utils.differences.finite_difference`). A second difference or a window sees the
zero-gradient ghost.

The sensors are a separate file because ``neurde.subgrid.shock`` builds the viscosity of the
shock-viscosity models on them. The entropy limiter of the LBM collision imports
``neighbourhood_median``. The file sits in ``neurde.subgrid``, which both solver families may
import.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import torch
from torch import Tensor

from neurde.utils.differences import (
    central_partials,
    curl,
    displaced,
    divergence,
    finite_difference,
    neighbours,
)
from neurde.utils.layout import spatial_axis


def pressure_curvature(pressure: Tensor, periodic: Sequence[bool]) -> Tensor:
    """
    Return the normalized second difference of the pressure along each axis, summed.

    The value per cell is ``|sum_a (p(x-e_a) - 2 p + p(x+e_a)) / (p(x-e_a) + 2 p + p(x+e_a))| / 3``.
    The sum runs over the axes ``a``, and the magnitude follows it. This is the switch of
    [@Lerogeron2025, Eq. A6], after [@Jameson1981]. The factor 1/3 is the paper's.
    ``s_c`` absorbs it.

    Args:
        pressure: The pressure of the gas, shape ``(B, 1, *spatial)``.
        periodic: One flag per spatial axis. ``True`` wraps the axis.

    Returns:
        The curvature of each cell, shape ``(B, 1, *spatial)``.
    """
    total = torch.zeros_like(pressure)
    for axis, wrap in enumerate(periodic):
        below, above = neighbours(pressure, axis, wrap=wrap)
        total = total + (below - 2.0 * pressure + above) / (
            below + 2.0 * pressure + above
        )
    return total.abs() / 3.0


def dilatation(
    velocity: Tensor, spacings: Sequence[float], periodic: Sequence[bool]
) -> Tensor:
    """
    Return ``div u`` by central differences over the cell *spacings*.

    Args:
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.
        periodic: One flag per spatial axis. ``True`` wraps the axis.

    Returns:
        The dilatation of each cell, shape ``(B, 1, *spatial)``.
    """
    partial = central_partials(velocity, periodic=periodic, spacing=spacings)
    return divergence(partial, len(periodic))


def enstrophy(
    velocity: Tensor, spacings: Sequence[float], periodic: Sequence[bool]
) -> Tensor:
    """
    Return the enstrophy ``omega_i omega_i`` by central differences over the *spacings*.

    The enstrophy is zero on a line.

    Args:
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.
        periodic: One flag per spatial axis. ``True`` wraps the axis.

    Returns:
        The enstrophy of each cell, shape ``(B, 1, *spatial)``.
    """
    dims = len(periodic)
    if dims == 1:
        return torch.zeros_like(velocity[:, :1])
    partial = central_partials(velocity, periodic=periodic, spacing=spacings)
    return curl(partial, dims).square().sum(dim=1, keepdim=True)


def derivative_sum(
    field: Tensor, order: int, spacings: Sequence[float], periodic: Sequence[bool]
) -> Tensor:
    """
    Return ``sum_j d^r f / dx_j^r`` over the cell *spacings*.

    Args:
        field: The field to differentiate, shape ``(B, 1, *spatial)``.
        order: The order ``r``. ``1`` takes the central difference. Any other value takes the
            second difference.
        spacings: The cell width along each axis.
        periodic: One flag per spatial axis. ``True`` wraps the axis.

    Returns:
        The sum of the derivatives of each cell, shape ``(B, 1, *spatial)``.
    """
    total = torch.zeros_like(field)
    for axis, (wrap, dx) in enumerate(zip(periodic, spacings, strict=True)):
        if order == 1:
            total = total + finite_difference(field, axis, wrap=wrap, spacing=dx)
        else:
            below, above = neighbours(field, axis, wrap=wrap)
            total = total + (below - 2.0 * field + above) / dx**2
    return total


def neighbourhood_median(field: Tensor, periodic: Sequence[bool]) -> Tensor:
    """
    Return the median of each cell's ``3 ** D`` neighbourhood, the cell itself included.

    The median is the middle of the sorted values.

    Args:
        field: The field, shape ``(B, 1, *spatial)``.
        periodic: One flag per spatial axis. ``True`` wraps the axis.

    Returns:
        The median of each cell, shape ``(B, 1, *spatial)``.
    """
    window = [field]
    for axis, wrap in enumerate(periodic):
        window = [
            displaced(values, spatial_axis(axis), offset, wrap=wrap)
            for values, offset in itertools.product(window, (-1, 0, 1))
        ]
    return torch.stack(window, dim=-1).median(dim=-1).values
