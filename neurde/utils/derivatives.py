# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spatial derivatives of a gridded field, spectral or finite difference.

The file is separate from ``neurde.utils.spectral`` because only this file chooses, for
each axis, between the spectral and the finite-difference derivative. The diagnostics
and the coarse-graining vorticity import it.

The derivative is spectral along a periodic axis and finite difference along any other.
A Fourier derivative of a field that is not periodic along the axis reads the jump
between its two ends as a discontinuity. It then rings across the whole domain. So a
derivative takes the axes that are not periodic (``non_periodic_axes``, none by default,
so every axis is periodic) and differences along those. The stencil is the second-order
central one, ``(f[i+1] - f[i-1]) / 2 dx``. The two end cells use the first-order
one-sided stencil, the stencil of ``numpy.gradient``
(:func:`~neurde.utils.differences.finite_difference`).

Every function is a torch kernel on the dtype and device of the tensor it receives. A
field is ``(*grid)`` and a vector field ``(D, *grid)``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable

import torch

from neurde.utils import differences
from neurde.utils.spectral import axis_spacings, spectral_derivative

Tensor = torch.Tensor


def derivative(
    field: Tensor,
    axis: int,
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> Tensor:
    """
    Return the derivative of a scalar field along a spatial axis.

    Args:
        field: Scalar field, shape ``(*grid)``.
        axis: Index of the spatial axis.
        spacing: Grid spacing ``dx``, one value for every axis or one value for each
            axis. Default 1.0.
        non_periodic_axes: Axes that use finite differences and not the Fourier
            derivative. Default none.

    Returns:
        The derivative, same shape as *field*.

    An axis of one cell has no variation, and its derivative is zero, whether the axis is
    periodic or not.
    """
    if axis not in non_periodic_axes:
        return spectral_derivative(field, axis, spacing=spacing)
    dx = axis_spacings(tuple(field.shape), spacing)[axis]
    return differences.finite_difference(
        field[None, None], axis, wrap=False, spacing=dx
    )[0, 0]


def partials(
    velocity: Tensor,
    *,
    spacing: float | Iterable[float],
    non_periodic_axes: Collection[int],
) -> differences.Partials:
    """
    Return the partial derivatives of a vector field, by axis.

    Args:
        velocity: Vector field, shape ``(D, *grid)``.
        spacing: Grid spacing ``dx``, one value for every axis or one value for each
            axis.
        non_periodic_axes: Axes that use finite differences and not the Fourier
            derivative.

    Returns:
        A function ``partial(i, j)`` that returns ``∂_i u_j``, shape ``(1, 1, *grid)``.
    """

    def partial(i: int, j: int) -> Tensor:
        return derivative(
            velocity[j], i, spacing=spacing, non_periodic_axes=non_periodic_axes
        )[None, None]

    return partial


def divergence(
    velocity: Tensor,
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> Tensor:
    """
    Return the divergence of a vector field.

    Args:
        velocity: Vector field, shape ``(D, *grid)``.
        spacing: Grid spacing ``dx``, one value for every axis or one value for each
            axis. Default 1.0.
        non_periodic_axes: Axes that use finite differences and not the Fourier
            derivative. Default none.

    Returns:
        ``div u``, shape ``(*grid)``.
    """
    partial = partials(velocity, spacing=spacing, non_periodic_axes=non_periodic_axes)
    return differences.divergence(partial, velocity.shape[0])[0, 0]


def vorticity(
    velocity: Tensor,
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> Tensor:
    """
    Return the vorticity of a velocity field.

    Args:
        velocity: Velocity field, shape ``(D, *grid)``, with ``D`` equal to 2 or 3.
        spacing: Grid spacing ``dx``, one value for every axis or one value for each
            axis. Default 1.0.
        non_periodic_axes: Axes that use finite differences and not the Fourier
            derivative. Default none.

    Returns:
        In 2D, ``d_x u_y - d_y u_x`` as a ``(*grid)`` scalar. In 3D, ``curl u`` as
        ``(3, *grid)``.

    Raises:
        ValueError: If ``D`` is not 2 or 3.
    """
    dim = velocity.shape[0]
    if dim not in (2, 3):
        raise ValueError(f"vorticity is implemented only for 2D/3D, got D={dim}")
    partial = partials(velocity, spacing=spacing, non_periodic_axes=non_periodic_axes)
    curl = differences.curl(partial, dim)[0]
    return curl[0] if dim == 2 else curl
