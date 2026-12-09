# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fractional shifts of a field by polynomial or spline interpolation.

The file holds the Lagrange and B-spline kernels, the ``Taps`` they produce, and the two
functions that apply taps to a field. ``StandardStream`` and the wall boundaries import
them. The kernels depend on the shift alone, so a separate file keeps this numerics free
of lattice and population bookkeeping.

A population displaced by ``s`` cells along an axis is, at node ``i``, the field at the
departure point ``i - s``. When ``s`` is not an integer, that point lies between nodes.
The value there is reconstructed from the neighbours. Split ``s = m + alpha`` with
``m = floor(s)`` and ``alpha`` in ``[0, 1)``. The node at upstream distance ``k`` from the
integer base ``i - m`` carries the weight ``L_k(alpha)``. This is the Lagrange basis
polynomial of the stencil ``offsets``, evaluated at ``alpha``.

The kernel decides how well a wave survives the many shifts of a rollout. Take a mode of
phase step ``theta = 2 pi / N`` per cell. One shift is off by ``O(theta**(degree + 1))``.
The error is a loss of amplitude when ``degree`` is odd and a wrong phase speed when it is
even. Linear interpolation (``degree`` 1, the first-order scheme of the shifted-lattice
literature) damps a wave that travels a hundred wavelengths to nothing. A cubic kernel
loses a few percent of it.

A cardinal B-spline kernel interpolates a field ``f`` as ``sum_m c_m B(x - m)``. The
coefficients ``c`` are chosen so that the spline passes through the samples. They are
``f`` filtered by the inverse of the sampled B-spline (the *prefilter*). The inverse is an
infinite filter. Its taps fall off geometrically, by 0.27 per node for a cubic and 0.43
for a quintic. The filter is truncated where the taps drop below
``SPLINE_PREFILTER_TOLERANCE`` (or the run's eps, if that is larger). It is applied, like
every kernel here, as a weighted sum of integer shifts. For the same error order, a
spline is more accurate than Lagrange interpolation, at the price of that long filter
[@Unser1993a; @Unser1993b; @Thevenaz2000].

For one shift of every cell, the prefilter and the evaluation are composed into the
single set of taps of `BSplineKernel.taps`. Where each cell has its own fraction (a
medium of link scales ``n(x)``), they are kept apart. The prefilter is the same for every
cell, so the stream applies it once to the field. Each cell then evaluates its own
departure point from the coefficients with `BSplineKernel.weights`
(`StandardStream.link_pulls`).

The weights sum to 1 on every stencil, so a uniform shift of a periodic field conserves
its sum exactly. A shift that varies in space does not. Interpolated streaming is not
conservative in general, and the error falls with the degree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import torch

from neurde.config.components.solver import InterpolationKernelConfig
from neurde.constants import SPLINE_PREFILTER_TOLERANCE
from neurde.utils.differences import displaced

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neurde.context.numeric import Numeric


class Taps(NamedTuple):
    """
    A shift as a weighted sum of integer shifts.

    The shift is ``out[i] = sum_j weights[j] * field[i - offsets[j]]``.

    Args:
        offsets: The integer shifts, in cells.
        weights: The weight of each shift, in the order of *offsets*.
    """

    offsets: tuple[int, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class LagrangeKernel:
    """
    Degree-``degree`` Lagrange interpolation on the ``degree + 1`` nodes ``offsets``.

    For odd degrees, the stencil is centred on the cell pair ``[0, 1]`` that holds
    ``alpha`` (``{0, 1}``, ``{-1, 0, 1, 2}``, ...). For even degrees, it is centred on
    node 0 (``{-1, 0, 1}``, ...). An even degree therefore favours the side of node 0 it extends
    to.

    Args:
        degree: The polynomial degree.
    """

    degree: int

    @property
    def offsets(self) -> tuple[int, ...]:
        """The nodes of the stencil, in whole steps from the integer base."""
        return _centred_offsets(self.degree)

    def weights(self, alpha: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Evaluate the Lagrange basis polynomials of ``offsets`` at *alpha*, one per node.

        Args:
            alpha: The fraction of a cell, in ``[0, 1)``. A tensor with a fraction per
                cell, or a single one.

        Returns:
            The weights, one per node, each shaped like *alpha*.
        """
        nodes = self.offsets
        weights = []
        for k in nodes:
            weight = torch.ones_like(alpha)
            for m in nodes:
                if m != k:
                    weight = weight * (alpha - m) / (k - m)
            weights.append(weight)
        return tuple(weights)

    def masked_weights(
        self, position: torch.Tensor, valid: Sequence[torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, ...]:
        """
        Evaluate the Lagrange basis polynomials of nodes ``0 .. degree`` at *position*.

        Only the nodes *valid* take part. A node that is not valid has weight zero, and the
        others interpolate without it, at the degree they leave. This serves a stencil that
        must not reach past a discontinuity. Such a stencil has fewer nodes the nearer it
        is.

        Args:
            position: The position to evaluate at, in cells from node 0. A tensor with a
                position per cell.
            valid: A bool tensor for each node, in the shape of *position*. None means
                every node is valid.

        Returns:
            The weights, one per node, each shaped like *position*.
        """
        nodes = range(self.degree + 1)
        weights = []
        for k in nodes:
            weight = torch.ones_like(position)
            for m in nodes:
                if m == k:
                    continue
                factor = (position - m) / (k - m)
                weight = weight * (
                    factor if valid is None else torch.where(valid[m], factor, 1.0)
                )
            weights.append(
                weight if valid is None else torch.where(valid[k], weight, 0.0)
            )
        return tuple(weights)

    def taps(self, shift: float) -> Taps:
        """
        Build the integer shifts and weights that displace a field by *shift* cells.

        *shift* can be any real number. A negative one is an interpolation and not an
        extrapolation, because the integer part is its floor. The method drops taps of
        weight exactly zero. When *shift* is an integer, one tap remains.

        Args:
            shift: The displacement, in cells.

        Returns:
            The taps of the shift.
        """
        return _point_taps(self, shift)


def _point_taps(kernel: LagrangeKernel, shift: float) -> Taps:
    """
    Build the taps of a kernel whose weights are explicit functions of the fraction.

    The taps are the nodes of ``offsets`` around the floor of *shift*, with those of weight
    zero dropped.

    Returns:
        The taps of the shift.
    """
    base = math.floor(shift)
    alpha = torch.tensor(shift - base, dtype=torch.float64)
    weights = [float(w) for w in kernel.weights(alpha)]
    kept = [(k + base, w) for k, w in zip(kernel.offsets, weights, strict=True) if w]
    offsets, kept_weights = zip(*kept, strict=True)
    return Taps(offsets, kept_weights)


def _convolve(first: Taps, second: Taps) -> Taps:
    """The taps of applying *first* and then *second*."""
    combined: dict[int, float] = {}
    for i, wi in zip(first.offsets, first.weights, strict=True):
        for j, wj in zip(second.offsets, second.weights, strict=True):
            combined[i + j] = combined.get(i + j, 0.0) + wi * wj
    offsets = sorted(combined)
    return Taps(tuple(offsets), tuple(combined[k] for k in offsets))


def _centred_offsets(degree: int) -> tuple[int, ...]:
    """
    List the ``degree + 1`` whole steps of a stencil, counted from the integer base.

    The steps lie around the cell pair that holds the fraction for odd degrees, and around
    node 0 for even ones.

    Returns:
        The steps, in increasing order.
    """
    first = -(degree // 2)
    return tuple(range(first, first + degree + 1))


def _bspline(degree: int, t: torch.Tensor) -> torch.Tensor:
    """
    Evaluate the centred cardinal B-spline of *degree* at *t*, a tensor of any shape.

    The spline is the ``degree + 1``-fold convolution of the box on ``[-1/2, 1/2]``. Its
    support is ``|t| < (degree + 1) / 2``. The function uses the Cox-de Boor recursion,
    whose terms are all positive. The closed form sums alternating binomials and loses
    1e-13 of the partition of unity at degree 5.

    Returns:
        The spline values, shaped like *t*.
    """
    if degree == 0:
        return ((t >= -0.5) & (t < 0.5)).to(t.dtype)
    half = (degree + 1) / 2
    return (
        (half + t) * _bspline(degree - 1, t + 0.5)
        + (half - t) * _bspline(degree - 1, t - 0.5)
    ) / degree


def _sampled_symbol(degree: int, theta: torch.Tensor) -> torch.Tensor:
    """
    Evaluate the symbol ``sum_j B(j) cos(j theta)`` of the sampled B-spline of *degree*.

    The angles *theta* have any shape. The symbol is positive, so it has an inverse.

    Returns:
        The symbol, shaped like *theta*.
    """
    half = (degree - 1) // 2
    nodes = torch.arange(-half, half + 1, dtype=theta.dtype, device=theta.device)
    shape = (-1, *[1] * theta.dim())
    return (
        _bspline(degree, nodes).reshape(shape) * torch.cos(nodes.reshape(shape) * theta)
    ).sum(dim=0)


@cache
def _prefilter(degree: int, tolerance: float) -> Taps:
    """
    Build the truncated inverse of the sampled B-spline of *degree*.

    The inverse turns samples into spline coefficients. The sampled spline ``b_j = B(j)``
    has the positive symbol ``sum_j b_j cos(j theta)``. The function reads its inverse off
    a circular grid, fine enough that the geometric tail has died long before it wraps.
    It cuts the inverse where a tap is below *tolerance* of the central one. It then
    renormalises the taps to sum to 1, so that a constant field passes through unchanged
    and a periodic sum is conserved.

    Returns:
        The taps of the inverse.
    """
    grid = 512
    theta = 2 * math.pi * torch.arange(grid, dtype=torch.float64) / grid
    inverse = torch.fft.ifft(1.0 / _sampled_symbol(degree, theta)).real
    reach = next(
        k
        for k in range(grid // 2)
        if abs(float(inverse[k])) < tolerance * float(inverse[0])
    )
    offsets = tuple(range(-reach, reach + 1))
    weights = [float(inverse[k]) for k in offsets]
    total = sum(weights)
    return Taps(offsets, tuple(w / total for w in weights))


@dataclass(frozen=True)
class BSplineKernel:
    """
    Cardinal B-spline interpolation of odd *degree*, 3 or 5.

    The kernel gives the prefilter and the ``degree + 1`` taps ``B(k - alpha)`` that
    evaluate the spline, as one set of taps. An integer shift needs neither. It is a single
    tap, exact, as for every kernel.

    Args:
        degree: The spline degree, 3 or 5.
        tolerance: The cut of the prefilter, relative to its central tap.
            `SPLINE_PREFILTER_TOLERANCE` unless the run's precision is coarser.
    """

    degree: int
    tolerance: float = SPLINE_PREFILTER_TOLERANCE

    @property
    def offsets(self) -> tuple[int, ...]:
        """The coefficient nodes of the spline that a fraction in ``[0, 1)`` touches."""
        return _centred_offsets(self.degree)

    @property
    def prefilter(self) -> Taps:
        """
        The taps that turn samples into spline coefficients.

        They sum to one.
        """
        return _prefilter(self.degree, self.tolerance)

    def prefilter_response(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the frequency response of the prefilter at the angles *theta*.

        The response is the inverse of the sampled spline's symbol, which `prefilter`
        truncates. It is exactly the filter on a periodic field, whose Fourier modes it
        multiplies. It is 1 at ``theta = 0``.

        Args:
            theta: The angles, of any shape, in radians.

        Returns:
            The response, shaped like *theta*.
        """
        return 1.0 / _sampled_symbol(self.degree, theta)

    def weights(self, position: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Evaluate ``B(position - j)`` for the nodes ``j = 0 .. degree``.

        These are the weights of the spline's coefficients at those nodes at *position*.
        They sum to one.

        Args:
            position: The positions, in cells from node 0. A tensor with one per cell.

        Returns:
            The weights, one per node, each shaped like *position*.
        """
        return tuple(
            _bspline(self.degree, position - j) for j in range(self.degree + 1)
        )

    def taps(self, shift: float) -> Taps:
        """
        Build the integer shifts and weights that displace a field by *shift* cells.

        The taps compose the prefilter with the evaluation of the spline. An integer
        *shift* is a single tap.

        Args:
            shift: The displacement, in cells.

        Returns:
            The taps of the shift.
        """
        base = math.floor(shift)
        alpha = shift - base
        if alpha == 0.0:
            return Taps((base,), (1.0,))
        reach = self.degree + 1
        nodes = torch.arange(-reach, reach + 1, dtype=torch.float64)
        evaluate = [
            (int(k) + base, float(w))
            for k, w in zip(nodes, _bspline(self.degree, nodes - alpha), strict=True)
        ]
        kept = [(k, w) for k, w in evaluate if w > 0.0]
        offsets, weights = zip(*kept, strict=True)
        return _convolve(self.prefilter, Taps(offsets, weights))


InterpolationKernel = LagrangeKernel | BSplineKernel


def kernel_from_config(
    config: InterpolationKernelConfig, numeric: Numeric
) -> InterpolationKernel:
    """
    Build the interpolation kernel that a configuration names.

    A B-spline kernel cuts its prefilter at the larger of the run's eps and
    ``SPLINE_PREFILTER_TOLERANCE``.

    Args:
        config: The kernel family and degree.
        numeric: The precision of the run.

    Returns:
        A ``LagrangeKernel`` or a ``BSplineKernel``.
    """
    match config.family:
        case "lagrange":
            return LagrangeKernel(config.degree)
        case "bspline":
            return BSplineKernel(
                config.degree, max(numeric.eps, SPLINE_PREFILTER_TOLERANCE)
            )


def shifted(
    field: torch.Tensor, taps: Taps, *, dim: int, periodic: bool
) -> torch.Tensor:
    """
    Displace *field* along *dim* by *taps*: ``sum_j w_j field[i - s_j]``.

    A periodic axis wraps. An open axis holds its edge value, so the two faces never mix.
    The domain boundary conditions overwrite the populations that arrive from outside.

    Args:
        field: The field to displace.
        taps: The integer shifts and weights.
        dim: The tensor axis to displace along.
        periodic: Whether the axis wraps.

    Returns:
        The displaced field, same shape as *field*.
    """
    out: torch.Tensor | None = None
    for offset, weight in zip(taps.offsets, taps.weights, strict=True):
        term = displaced(field, dim, -offset, wrap=periodic)
        out = weight * term if out is None else out + weight * term
    assert out is not None
    return out


def shifted_within(
    field: torch.Tensor,
    taps: Taps,
    *,
    dim: int,
    periodic: bool,
    fluid: torch.Tensor,
) -> torch.Tensor:
    """
    Displace *field* along *dim* by *taps*, with no population crossing a solid cell.

    :func:`shifted` mixes a cell with its neighbours. A fluid cell beside a wall therefore
    reads the solid cell on the other side and gives it a share. The wall is porous to
    the shift. A flat wall made ``shift * rho_solid`` of mass per row per step. The wall
    did not reflect the fractional part of a displacement. Here a tap moves a population
    only between two fluid cells. The share a tap would send into a solid cell stays where
    it was. Every fluid cell's weights still sum to one, and a closed box keeps its mass
    exactly. The function returns solid cells as they were.

    Args:
        field: The populations, ``(B, ..., *grid)``, with the axis *dim*.
        taps: The integer shifts and weights.
        dim: The tensor axis to displace along.
        periodic: Whether the axis wraps.
        fluid: The fluid cells, ``(*grid)``, true where a cell is fluid.

    Returns:
        The displaced field, same shape as *field*.
    """
    mask = fluid.reshape(*([1] * (field.ndim - fluid.ndim)), *fluid.shape).to(
        field.dtype
    )
    out = torch.zeros_like(field)
    for offset, weight in zip(taps.offsets, taps.weights, strict=True):
        arrives = mask * displaced(mask, dim, -offset, wrap=periodic)
        stays = mask * (1.0 - displaced(mask, dim, offset, wrap=periodic))
        moved = displaced(field, dim, -offset, wrap=periodic)
        out = out + weight * (arrives * moved + stays * field)
    return torch.where(mask.bool(), out, field)
