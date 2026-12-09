# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The candidate stencils of a TENO scheme of any order, generated exactly.

:mod:`neurde.solver.finite_volume.reconstruction.teno` imports it. It is a separate file because
it works in exact rational arithmetic and holds no tensor. ``teno.py`` turns its results
into floats once for each scheme.

A K-point TENO scheme reconstructs the value of a profile from the averages of ``K`` cells.
The sources are [@Fu2016] and [@Takagi2023, Sec. 2.2]. The value is the convex
combination of the polynomials of ``K - 2`` candidate stencils of growing width. Each has
the linear weight that makes the combination the polynomial through all ``K`` cells where
every candidate is smooth. The scheme drops the candidates that a discontinuity crosses.
Everything that the scheme needs of a stencil is rational in the cell averages. So the
file derives it once, in exact arithmetic, for any ``K``:

* The **stencils**: three of width three (centred, downwind and upwind of the face). Then
  a downwind one and an upwind one of each width from four up to ``K - 2``. Their union is
  the ``K`` cells ``-(K - 1) // 2 .. K // 2`` around the cell, in cell offsets.
* The **coefficients** of the polynomial of a stencil, as a linear form in its averages,
  at any position ``x`` of the cell. The face is ``x = 1/2``.
* The **smoothness** of the polynomial of a stencil. It is the quadratic form in its
  averages of the sum of the squared derivatives of the polynomial over the cell
  [@Jiang1996].
* The **linear weights** ``d_k(x)`` of the candidates at a position. The file finds them
  by requiring that the weighted candidates are the polynomial of the full stencil.

The averages are over cells of unit width centred at the integers. A stencil is a pair of
offsets ``(lowest, highest)``. A polynomial is a list of coefficients in ``x``, from the
constant term. The position ``x`` is in cell widths from the centre of the cell at
offset zero.
"""

from __future__ import annotations

from fractions import Fraction
from functools import cache

type Poly = list[Fraction]
type Stencil = tuple[int, int]

MIN_POINTS = 5
"""
The least ``K``.

It gives three candidates of width three.
"""


def poly_add(a: Poly, b: Poly) -> Poly:
    """
    Add two polynomials.

    Args:
        a: The first polynomial, a list of coefficients from the constant term.
        b: The second polynomial, in the same form.

    Returns:
        The sum, with the length of the longer polynomial.
    """
    size = max(len(a), len(b))
    return [
        (a[n] if n < len(a) else Fraction(0)) + (b[n] if n < len(b) else Fraction(0))
        for n in range(size)
    ]


def poly_mul(a: Poly, b: Poly) -> Poly:
    """
    Multiply two polynomials.

    Args:
        a: The first polynomial, a list of coefficients from the constant term.
        b: The second polynomial, in the same form.

    Returns:
        The product.
    """
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            out[i + j] += u * v
    return out


def poly_scale(a: Poly, factor: Fraction) -> Poly:
    """
    Multiply a polynomial by a constant.

    Args:
        a: The polynomial, a list of coefficients from the constant term.
        factor: The constant.

    Returns:
        The scaled polynomial.
    """
    return [factor * u for u in a]


def poly_derivative(a: Poly) -> Poly:
    """
    Differentiate a polynomial.

    Args:
        a: The polynomial, a list of coefficients from the constant term.

    Returns:
        The derivative. The derivative of a constant is the list with the single entry zero.
    """
    return [n * a[n] for n in range(1, len(a))] or [Fraction(0)]


def poly_integral(a: Poly, lo: Fraction, hi: Fraction) -> Fraction:
    """
    Integrate a polynomial over an interval.

    Args:
        a: The polynomial, a list of coefficients from the constant term.
        lo: The start of the interval.
        hi: The end of the interval.

    Returns:
        The integral from *lo* to *hi*, exact.
    """
    return sum(
        (u * (hi ** (n + 1) - lo ** (n + 1)) / (n + 1) for n, u in enumerate(a)),
        Fraction(0),
    )


def poly_value(a: Poly, x: Fraction) -> Fraction:
    """
    Evaluate a polynomial at a point.

    Args:
        a: The polynomial, a list of coefficients from the constant term.
        x: The point.

    Returns:
        The value, exact.
    """
    return sum((u * x**n for n, u in enumerate(a)), Fraction(0))


def stencils(points: int) -> tuple[Stencil, ...]:
    """
    List the candidate stencils of the scheme of *points* cells.

    The stencils are for the face on the high side of the cell. The order is centred,
    downwind, upwind, then the downwind and the upwind stencil of each width from four. The
    last stencil of an even scheme is a downwind one only.

    Args:
        points: The number of cells of the scheme, at least :data:`MIN_POINTS`.

    Returns:
        The ``points - 2`` stencils, each a pair ``(lowest, highest)`` of cell offsets.

    Raises:
        ValueError: If ``points`` is below :data:`MIN_POINTS`.
    """
    if points < MIN_POINTS:
        raise ValueError(
            f"a TENO scheme has at least {MIN_POINTS} points, got {points}"
        )
    out: list[Stencil] = [(-1, 1), (0, 2), (-2, 0)]
    width = 4
    while len(out) < points - 2:
        out.append((0, width - 1))
        if len(out) < points - 2:
            out.append((-(width - 1), 0))
        width += 1
    return tuple(out)


def full_stencil(points: int) -> Stencil:
    """
    Return the cells of the scheme, ``-(points - 1) // 2 .. points // 2``.

    Args:
        points: The number of cells of the scheme.

    Returns:
        The pair ``(lowest, highest)`` of cell offsets.
    """
    return (-((points - 1) // 2), points // 2)


@cache
def interpolation(stencil: Stencil) -> tuple[Poly, ...]:
    """
    Return the polynomial through the averages of the cells of *stencil*.

    The result is one polynomial in ``x`` for each average. The value of the polynomial
    at ``x`` is a sum over the cells ``o``. Each term is the average of cell ``o`` times
    entry ``o - lowest`` at ``x``.

    The primitive of the profile is the running sum of the averages at the faces of the
    cells. The method differentiates the polynomial of degree ``width`` through those values.

    Args:
        stencil: The pair ``(lowest, highest)`` of cell offsets.

    Returns:
        One polynomial for each cell of the stencil, in order of the offsets.
    """
    lowest, highest = stencil
    width = highest - lowest + 1
    nodes = [Fraction(lowest) - Fraction(1, 2) + k for k in range(width + 1)]
    basis: list[Poly] = []
    for k in range(width + 1):
        poly: Poly = [Fraction(1)]
        for n, node in enumerate(nodes):
            if n != k:
                poly = poly_mul(poly, [-node, Fraction(1)])
        basis.append(poly_scale(poly, 1 / poly_value(poly, nodes[k])))
    slopes = [poly_derivative(poly) for poly in basis]
    # f_j enters the primitive at every face above it
    out: list[Poly] = []
    for j in range(width):
        total: Poly = [Fraction(0)]
        for k in range(j + 1, width + 1):
            total = poly_add(total, slopes[k])
        out.append(total)
    return tuple(out)


def coefficients(stencil: Stencil, x: Fraction) -> tuple[Fraction, ...]:
    """
    Compute the weights of a stencil's averages in the value of its polynomial at *x*.

    Args:
        stencil: The pair ``(lowest, highest)`` of cell offsets.
        x: The position, in cell widths from the centre of the cell. The high face is ``1/2``.

    Returns:
        One weight for each cell of the stencil.
    """
    return tuple(poly_value(poly, x) for poly in interpolation(stencil))


@cache
def smoothness(stencil: Stencil) -> tuple[tuple[Fraction, ...], ...]:
    """
    Return the symmetric matrix ``B`` of the smoothness of a stencil.

    The indicator is ``beta = f^T B f`` for the averages ``f`` of the stencil. It is ``beta = sum_{q >= 1} int_{-1/2}^{1/2} (d^q p / dx^q)^2 dx``,
    with ``p`` the polynomial of the stencil.

    Args:
        stencil: The pair ``(lowest, highest)`` of cell offsets.

    Returns:
        The matrix, as a tuple of rows, exact.
    """
    polys = interpolation(stencil)
    half = Fraction(1, 2)
    size = len(polys)
    matrix = [[Fraction(0)] * size for _ in range(size)]
    derivatives = [[poly] for poly in polys]
    for chain in derivatives:
        for _ in range(size - 1):
            chain.append(poly_derivative(chain[-1]))
    for i in range(size):
        for j in range(i, size):
            value = sum(
                (
                    poly_integral(poly_mul(a, b), -half, half)
                    for a, b in zip(derivatives[i][1:], derivatives[j][1:], strict=True)
                ),
                Fraction(0),
            )
            matrix[i][j] = matrix[j][i] = value
    return tuple(tuple(row) for row in matrix)


def embed(
    stencil: Stencil, full: Stencil, values: tuple[Fraction, ...]
) -> list[Fraction]:
    """
    Put one value per cell of *stencil* in a list of one value per cell of *full*.

    Args:
        stencil: The pair ``(lowest, highest)`` of cell offsets of the small stencil.
        full: The pair ``(lowest, highest)`` of cell offsets of the full stencil.
        values: One value for each cell of ``stencil``.

    Returns:
        The values in the cells of ``full``, and zero in the other cells.
    """
    out = [Fraction(0)] * (full[1] - full[0] + 1)
    for n, value in enumerate(values):
        out[stencil[0] - full[0] + n] = value
    return out


def solve_exact(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """
    Solve the system ``matrix @ d = rhs`` with rationals, by elimination.

    The system must be consistent. It can have more equations than unknowns.

    Args:
        matrix: The rows of the coefficient matrix.
        rhs: The right-hand side, one entry for each row.

    Returns:
        The solution, one entry for each unknown.

    Raises:
        ValueError: If the columns are linearly dependent, or the system has no solution.
    """
    rows = [row[:] + [b] for row, b in zip(matrix, rhs, strict=True)]
    unknowns = len(matrix[0])
    pivot_row = 0
    pivots: list[int] = []
    for col in range(unknowns):
        pick = next((r for r in range(pivot_row, len(rows)) if rows[r][col] != 0), None)
        if pick is None:
            raise ValueError("the candidate stencils are linearly dependent")
        rows[pivot_row], rows[pick] = rows[pick], rows[pivot_row]
        rows[pivot_row] = [v / rows[pivot_row][col] for v in rows[pivot_row]]
        for r in range(len(rows)):
            if r != pivot_row and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[pivot_row])]
        pivots.append(col)
        pivot_row += 1
    if any(row[-1] != 0 for row in rows[pivot_row:]):
        raise ValueError(
            "the candidates do not combine into the polynomial of the full stencil"
        )
    return [rows[n][-1] for n in range(unknowns)]


def linear_weights(points: int, x: Fraction = Fraction(1, 2)) -> tuple[Fraction, ...]:
    """
    Compute the linear weights ``d_k`` of the candidates of a *points*-cell scheme.

    The weights are those at position *x* for which ``sum_k d_k p_k(x)`` is the polynomial
    through all the cells. At the face ``x = 1/2``, they are those of the paper. For six
    points they are ``9/20, 6/20, 1/20, 4/20``.

    Args:
        points: The number of cells of the scheme, at least :data:`MIN_POINTS`.
        x: The position, in cell widths from the centre of the cell. Default ``1/2``, the
            high face.

    Returns:
        One weight for each candidate stencil of :func:`stencils`, exact.
    """
    full = full_stencil(points)
    candidates = stencils(points)
    target = embed(full, full, coefficients(full, x))
    columns = [embed(s, full, coefficients(s, x)) for s in candidates]
    matrix = [[column[row] for column in columns] for row in range(len(target))]
    return tuple(solve_exact(matrix, target))
