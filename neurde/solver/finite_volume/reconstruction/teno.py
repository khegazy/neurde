# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
TENO profiles of any order.

:mod:`neurde.solver.finite_volume.reconstruction.schemes` and ``thinc.py`` import it. It turns the
exact tables of :mod:`neurde.solver.finite_volume.reconstruction.stencils` into tensor kernels. The
sources are [@Fu2016] and [@Takagi2023].

A K-point TENO scheme reconstructs the profile of a cell from the averages of ``K`` cells.
The profile is the convex combination of the polynomials of ``K - 2`` candidate stencils
of growing width. Each candidate has the linear weight that makes the combination the
polynomial through all ``K`` cells where every candidate is smooth. The scheme drops the
candidates that a discontinuity crosses. The stencils, their polynomials, their
smoothness indicators and their linear weights come from ``stencils.py``. They are exact
for every ``K``. They reproduce the formulas of the paper for six and eight points to the
digit, and the TENO5 scheme of [@Fu2016].

The paper reconstructs the value at a face. Here the whole polynomial is the profile, so
that a transport reads it anywhere in the cell. Examples are the departure point of the
face step and the interval that a characteristic sweeps in the flux form. The weights of
the paper are those of the face ``x = 1/2``. At another position, the linear weights that
reproduce the full polynomial are negative in the middle of the cell. The linear weight
of the centred stencil is 1.2 at the centre. So they cannot be the convex weights of a
scheme that drops stencils. The profile is therefore:

* Where no candidate is dropped, the polynomial through all ``K`` cells. It has degree
  ``K - 1``. It is the linear scheme, of order ``K`` everywhere in the cell and not only
  at the face.
* Where a candidate is dropped, the weights of the face renormalised over the candidates
  that are kept. The profile is the convex combination of their polynomials. It is
  ENO-like, bounded by what the stencils see.

The value at the high face is then the TENO value of the paper, for the stencils biased
toward that face. The profile of the face on the low side is the same function of the
cells in reverse order. A transport reads a position on either side of the centre. So the
profile is the mean of the two. Each preserves the average of the cell. Where nothing is
dropped, both are the polynomial through the cells, which is the same for an odd number of
points.

The scale separation, the cut-off and the assembly are those of the paper. Each candidate
has

``gamma_k = (1 + tau / (beta_k + eps))^q``,  ``chi_k = gamma_k / sum_j gamma_j``,

and the scheme drops it (``delta_k = 0``) where ``chi_k < C_T``. The reference ``tau`` is
the sixth-order ``|beta_K - (beta_1 + beta_2 + 4 beta_0) / 6|`` of the paper for
``K >= 6``, with the three candidates of width three. For ``K = 5`` it is
``|beta_upwind - beta_downwind|`` of [@Fu2016]. The cut-off is ``1e-5`` for five points
and ``1e-7`` for more points, as in the paper.

The indicators are formed from the differences of the cells from the middle one. The
indicator of a constant is then zero whatever its size. A field of density one with a
small perturbation has no cancellation of the ones. The indicators are compared with the
scale of the cells. They are formed from the ratios to the largest. So a jump of any size
and a data type of any precision neither overflows nor changes what the scheme cuts.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

import numpy
import torch

from neurde.solver.finite_volume.reconstruction.profile import Profile
from neurde.solver.finite_volume.reconstruction.stencils import (
    MIN_POINTS,
    full_stencil,
    interpolation,
    linear_weights,
    smoothness,
    stencils,
)
from neurde.utils.compile import cached_compiled, compile_enabled
from neurde.utils.tensor import dtype_eps, dtype_tiny

Tensor = torch.Tensor

TENO_SHARPNESS = 6
"""``q``: the power of the scale separation of the smoothness indicators."""

TENO_CUTOFF = 1.0e-5
"""
``C_T`` of the five-point scheme.

[@Fu2016] gives a range from 1e-4, which is more robust, to 1e-7, which is less
dissipative.
"""

TENO_CUTOFF_HIGH = 1.0e-7
"""
``C_T`` of the schemes of six points and more.

The value follows [@Fu2019; @Takagi2023].
"""

kernel_cache: dict[tuple[int, float, int], Callable[..., list[Tensor]]] = {}
"""The compiled :func:`oriented_terms` of a scheme, by points, cut-off, sharpness."""

EIGENVALUE_FLOOR = 1.0e-13
"""
The fraction of the largest eigenvalue below which an eigenvalue is dropped.

The smoothness matrix of a stencil has the constants in its null space. An eigenvalue
below this fraction belongs to that null space.
"""


def window_radius(points: int) -> int:
    """
    Return the cells on each side of the middle one that :func:`teno_profile` reads.

    The reversed window gives the face on the other side.

    Args:
        points: The number of cells of the scheme.

    Returns:
        The radius of the window, ``points // 2``.
    """
    return points // 2


def teno_cutoff(points: int) -> float:
    """
    Return the cut-off ``C_T`` of the TENO scheme of *points* cells.

    Args:
        points: The number of cells of the scheme.

    Returns:
        :data:`TENO_CUTOFF` for five points, :data:`TENO_CUTOFF_HIGH` for more.
    """
    return TENO_CUTOFF if points == MIN_POINTS else TENO_CUTOFF_HIGH


type Pairs = tuple[tuple[int, float], ...]
"""A linear form in the cell differences from the middle, as ``(offset, weight)``."""


@dataclass(frozen=True)
class TenoTables:
    """
    What the scheme of ``K`` points needs of its stencils, as python numbers.

    The weights are sparse. A stencil of width three reads three of the ``K`` cells. So the
    profile is formed from a few multiply-adds of whole fields, which a compiled step fuses.
    It is not formed from dense products of small matrices, which no kernel runs well on a
    long field.

    Args:
        smoothness: For each candidate, the smoothness as ``sum_i lambda_i (form_i . d)^2``.
            It is the eigen-decomposition of its positive semi-definite matrix, which is a sum
            of squares and cannot cancel.
        whole_smoothness: The same for the full stencil.
        candidate_terms: For each candidate, the coefficients of ``x^n``, ``n = 1 .. K - 1``,
            of its polynomial.
        whole_terms: The same for the polynomial through all the cells.
        linear: The linear weights of the candidates at the face.
    """

    smoothness: tuple[tuple[tuple[float, Pairs], ...], ...]
    whole_smoothness: tuple[tuple[float, Pairs], ...]
    candidate_terms: tuple[tuple[Pairs, ...], ...]
    whole_terms: tuple[Pairs, ...]
    linear: tuple[float, ...]


@cache
def tables(points: int) -> TenoTables:
    """
    Build the :class:`TenoTables` of the scheme of *points* cells.

    The tables come from the exact generator.

    Args:
        points: The number of cells of the scheme, at least five.

    Returns:
        The tables of the scheme. The function caches them.
    """
    low, high = full_stencil(points)
    rows = stencils(points)

    def pairs(values: Sequence[Fraction], first: int) -> Pairs:
        return tuple(
            (first + j, float(v))
            for j, v in enumerate(values)
            if v != 0 and first + j != 0
        )

    def monomials(stencil: tuple[int, int]) -> tuple[Pairs, ...]:
        polys = interpolation(stencil)
        degree = max(len(poly) for poly in polys)
        return tuple(
            pairs(
                [poly[n] if n < len(poly) else Fraction(0) for poly in polys],
                stencil[0],
            )
            for n in range(1, degree)
        )

    def squares(stencil: tuple[int, int]) -> tuple[tuple[float, Pairs], ...]:
        matrix = numpy.array([[float(v) for v in row] for row in smoothness(stencil)])
        values, vectors = numpy.linalg.eigh(matrix)
        return tuple(
            (
                float(value),
                pairs([Fraction(float(c)) for c in vectors[:, i]], stencil[0]),
            )
            for i, value in enumerate(values)
            if value > EIGENVALUE_FLOOR * values[-1]
        )

    return TenoTables(
        smoothness=tuple(squares(s) for s in rows),
        whole_smoothness=squares((low, high)),
        candidate_terms=tuple(monomials(s) for s in rows),
        whole_terms=monomials((low, high)),
        linear=tuple(float(d) for d in linear_weights(points)),
    )


def polynomial_terms(cells: Sequence[Tensor], points: int) -> list[Tensor]:
    """
    Compute the coefficients of ``x^n`` of the polynomial through the cells.

    The powers are ``n = 1 .. points - 1``. The cells are the odd ``points`` that centre on the middle one, or the window that the
    TENO scheme of that many points reads. This is the linear scheme with nothing cut.

    Args:
        cells: The cell averages of the window, in order along the axis.
        points: The number of cells of the scheme.

    Returns:
        The coefficients, from ``x`` up, as tensors of the shape of one cell.
    """
    radius = window_radius(points)
    middle = cells[radius]
    low, high = full_stencil(points)
    difference = {o: cells[radius + o] - middle for o in range(low, high + 1) if o != 0}
    return [
        sum((w * difference[o] for o, w in pairs), torch.zeros_like(middle))
        for pairs in tables(points).whole_terms
    ]


def combiner(difference: dict[int, Tensor], like: Tensor) -> Callable[[Pairs], Tensor]:
    """
    Build the function that evaluates a linear form on the differences of the cells.

    Args:
        difference: The difference of each cell from the middle one, by cell offset.
        like: A tensor that gives the shape, the dtype and the device of the result.

    Returns:
        The function that takes ``(offset, weight)`` pairs and returns the weighted sum of
        the differences.
    """

    def combine(pairs: Pairs) -> Tensor:
        return sum((w * difference[o] for o, w in pairs), torch.zeros_like(like))

    return combine


def selection(
    cells: Sequence[Tensor], points: int, cut: float, sharpness: int
) -> tuple[dict[int, Tensor], list[Tensor]]:
    """
    Select the candidate stencils that a discontinuity does not cross.

    The function returns the differences of the cells of the window from the middle one, and
    the flag ``delta_k`` of each candidate stencil. The flag is one where the stencil is smooth.
    It is zero where the scale separation of the paper cuts the stencil as crossed by a
    discontinuity. The scheme is that of *points* cells, biased toward the high face of the
    middle cell.

    Args:
        cells: The cell averages of the window, in order along the axis.
        points: The number of cells of the scheme.
        cut: The cut-off ``C_T``.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        The differences by cell offset, and the flags of the candidates.
    """
    radius = window_radius(points)
    middle = cells[radius]
    low, high = full_stencil(points)
    difference = {o: cells[radius + o] - middle for o in range(low, high + 1) if o != 0}
    table = tables(points)
    combine = combiner(difference, middle)

    def squared(forms: tuple[tuple[float, Pairs], ...]) -> Tensor:
        return sum(
            (lam * combine(form) ** 2 for lam, form in forms), torch.zeros_like(middle)
        )

    indicators = [squared(forms) for forms in table.smoothness]
    if points == MIN_POINTS:
        separation = (indicators[1] - indicators[2]).abs()
    else:
        separation = (
            squared(table.whole_smoothness)
            - (indicators[1] + indicators[2] + 4.0 * indicators[0]) / 6.0
        ).abs()
    scale = functools.reduce(torch.maximum, (c.abs() for c in cells))
    floor = dtype_eps(scale) ** 2 * scale * scale + dtype_tiny(scale)
    ratios = [1.0 + separation / (b + floor) for b in indicators]
    largest = functools.reduce(torch.maximum, ratios)
    powers = [(r / largest) ** sharpness for r in ratios]
    threshold = cut * sum(powers[1:], powers[0])
    return difference, [(p >= threshold).to(middle.dtype) for p in powers]


def oriented_terms(
    cells: Sequence[Tensor], points: int, cut: float, sharpness: int
) -> list[Tensor]:
    """
    Compute the ``x^n`` coefficients, ``n = 1 .. points - 1``, of the TENO polynomial.

    The polynomial is that of the middle cell, biased toward its high face. The function
    takes tensors alone, so that a compiled step fuses its many pointwise operations into a
    few kernels.

    Args:
        cells: The cell averages of the window, in order along the axis.
        points: The number of cells of the scheme.
        cut: The cut-off ``C_T``.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        The coefficients, from ``x`` up, as tensors of the shape of one cell.
    """
    middle = cells[window_radius(points)]
    difference, keep = selection(cells, points, cut, sharpness)
    table = tables(points)
    combine = combiner(difference, middle)
    kept = [d * k for d, k in zip(table.linear, keep, strict=True)]
    norm = sum(kept[1:], kept[0])
    everything = sum(keep[1:], keep[0]) == len(keep)

    terms = []
    for n in range(points - 1):
        selected = (
            sum(
                (
                    k * combine(candidate[n])
                    for k, candidate in zip(kept, table.candidate_terms, strict=True)
                    if n < len(candidate)
                ),
                torch.zeros_like(middle),
            )
            / norm
        )
        terms.append(torch.where(everything, combine(table.whole_terms[n]), selected))
    return terms


def oriented_profile(
    cells: Sequence[Tensor],
    points: int,
    cutoff: float | None = None,
    sharpness: int = TENO_SHARPNESS,
) -> Profile:
    """
    Build the TENO profile of the middle cell, biased toward its high face.

    The profile comes from the ``points`` cells ``j - (points - 1) // 2 .. j + points // 2``
    of *cells*, with ``j`` the middle one. Its value at ``x = 1/2`` is the TENO value of the
    paper at that face.

    Args:
        cells: The cell averages of the window, in order along the axis. The window has
            ``2 * window_radius(points) + 1`` cells.
        points: The number of cells of the scheme, at least five.
        cutoff: The cut-off ``C_T``. ``None`` takes :func:`teno_cutoff`.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        The profile of the middle cell.

    Raises:
        ValueError: If ``points`` is below five, or ``cells`` has the wrong number of cells.
    """
    if points < MIN_POINTS:
        raise ValueError(f"TENO has at least {MIN_POINTS} points, got {points}")
    if len(cells) != 2 * window_radius(points) + 1:
        raise ValueError(
            f"TENO{points} reads {2 * window_radius(points) + 1} cells, got {len(cells)}"
        )
    cut = teno_cutoff(points) if cutoff is None else cutoff
    key = (points, cut, sharpness)
    kernel = (
        cached_compiled(
            kernel_cache,
            key,
            lambda: functools.partial(
                oriented_terms, points=points, cut=cut, sharpness=sharpness
            ),
            dynamic=True,
        )
        if compile_enabled()
        else functools.partial(
            oriented_terms, points=points, cut=cut, sharpness=sharpness
        )
    )
    terms = kernel(cells)
    return Profile(cells[window_radius(points)], terms[0], terms[1], tuple(terms[2:]))


def teno_profile(
    cells: Sequence[Tensor],
    points: int,
    cutoff: float | None = None,
    sharpness: int = TENO_SHARPNESS,
) -> Profile:
    """
    Build the TENO profile of the middle cell.

    The profile is the mean of two profiles. One is biased toward the high face. The other is
    biased toward the low face: the same function of the cells in reverse order, read at ``-x``.

    Args:
        cells: The cell averages of the window, in order along the axis.
        points: The number of cells of the scheme, at least five.
        cutoff: The cut-off ``C_T``. ``None`` takes :func:`teno_cutoff`.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        The profile of the middle cell.
    """
    high = oriented_profile(cells, points, cutoff, sharpness)
    low = oriented_profile(cells[::-1], points, cutoff, sharpness).mirrored()
    return high.averaged_with(low)
