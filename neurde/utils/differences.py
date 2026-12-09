# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Finite differences of a cell-centred field over a Cartesian grid.

This file is the one definition of an axis-aligned finite difference. The forcing, the
subgrid closures, the flow sensors, the finite-volume step and the shallow-water
correction all use it. The lattice's isotropic gradient takes its cells from the links
of the lattice and stays with the lattice.

A difference is ``sum_j a_j (f_{i+j} - f_{i-j}) / dx``. The weights ``a_j`` follow from
the number of points and the *symbol* that the difference must have
(:func:`derivative_weights`). The plain central difference ``(f_{i+1} - f_{i-1}) / 2 dx``
has three points and the symbol ``k``. It wraps on a periodic axis. At the first and last
cell of an open axis it reads a ghost past the edge (:func:`displaced`). A ghost of degree
1 makes it one-sided and first order. A field is ``(B, C, *spatial)``, and spatial axis
``i`` is dimension ``i + 2``.

A second difference is ``sum_j b_j (f_{i+j} - 2 f_i + f_{i-j}) / dx^2``
(:func:`second_derivative_weights`). A caller whose field has no ``(B, C)`` axes gives
:func:`weighted_difference` and :func:`weighted_second_difference` its own read of the
shifted field.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import cache, reduce

import torch

from neurde.utils.layout import spatial_axis

Tensor = torch.Tensor

type Partials = Callable[[int, int], Tensor]
"""The partial ``∂_i field_j`` as ``partial(i, j)``, shape ``(B, 1, *spatial)``."""


def extrapolation_weights(steps: int, degree: int) -> tuple[float, ...]:
    """
    Return the Lagrange weights that extrapolate past the end of a line.

    The weights belong to the ``degree + 1`` cells at the end of a line, nearest first.
    Their polynomial of that degree gives the value *steps* cells past the end. The
    nodes are at ``0, -1, ..., -degree``. Degree 0 gives ``(1,)``, the end cell
    repeated.

    Args:
        steps: Distance past the end of the line, in cells.
        degree: Degree of the polynomial. It is at least 0.

    Returns:
        The ``degree + 1`` weights, nearest cell first.
    """
    nodes = [-m for m in range(degree + 1)]
    weights = []
    for m, node in enumerate(nodes):
        weight = 1.0
        for other, x in enumerate(nodes):
            if other != m:
                weight *= (steps - x) / (node - x)
        weights.append(weight)
    return tuple(weights)


def open_ghost(
    field: torch.Tensor, dim: int, count: int, *, right: bool, degree: int
) -> torch.Tensor:
    """
    Return the *count* ghost cells past one edge of a line, the cells nearest it last.

    Degree 0 repeats the edge cell. A higher *degree* extrapolates the polynomial of that
    degree through the cells at the edge (:func:`extrapolation_weights`).

    Args:
        field: The field whose ghost cells are built.
        dim: The dimension of the line.
        count: The number of ghost cells.
        right: If true, the ghost cells lie past the last cell, and else before the first.
        degree: Degree of the ghost polynomial.

    Returns:
        The ghost cells, shape of *field* with *count* cells along *dim*.

    Raises:
        ValueError: If the line has fewer than ``degree + 1`` cells.
    """
    n = field.shape[dim]
    if degree >= n:
        raise ValueError(
            f"a ghost of degree {degree} needs {degree + 1} cells, the line has {n}"
        )
    if degree == 0:
        edge = field.narrow(dim, n - 1 if right else 0, 1)
        return edge.expand(*field.shape[:dim], count, *field.shape[dim + 1 :])
    # the ghosts nearest the edge first, as many as the offset reads past it
    starts = (
        [n - 1 - m for m in range(degree + 1)] if right else list(range(degree + 1))
    )
    nodes = [field.narrow(dim, start, 1) for start in starts]
    steps = range(1, count + 1) if right else range(count, 0, -1)
    return torch.cat(
        [
            sum(
                (
                    w * node
                    for w, node in zip(extrapolation_weights(step, degree), nodes)
                ),
                start=torch.zeros_like(nodes[0]),
            )
            for step in steps
        ],
        dim=dim,
    )


def displaced(
    field: torch.Tensor, dim: int, offset: int, *, wrap: bool, degree: int = 0
) -> torch.Tensor:
    """
    Return a field read at the index ``i + offset`` along a dimension.

    The result at index ``i`` is *field* at ``i + offset``, for every ``i``. Past the
    grid the read wraps when *wrap* is true, on a periodic axis. On an open axis the
    read is the ghost that the edge defines. By default the ghost is the edge value
    repeated, the zero-gradient ghost. The streaming and the gathers of the calculators
    use the same ghost there. So the cell on an open face reads the state its boundary
    condition set. With a *degree* above 0 the ghost is the extrapolation of the
    polynomial of that degree through the cells at the edge
    (:func:`extrapolation_weights`). It reads a field that is a polynomial of that
    degree exactly. A zero *offset* returns *field* itself.

    Args:
        field: The field to read.
        dim: The dimension to read along.
        offset: Signed distance, in cells, from each index to the cell read.
        wrap: If true, the axis is periodic and the read wraps. If false, the axis is
            open.
        degree: Degree of the ghost polynomial on an open axis. Default 0.

    Returns:
        The displaced field, same shape as *field*.
    """
    if offset == 0:
        return field
    if wrap:
        return torch.roll(field, -offset, dim)
    n = field.shape[dim]
    held = min(abs(offset), n)
    ghost = open_ghost(field, dim, held, right=offset > 0, degree=degree)
    kept = field.narrow(dim, held if offset > 0 else 0, n - held)
    return torch.cat((kept, ghost) if offset > 0 else (ghost, kept), dim=dim)


def neighbours(field: Tensor, axis: int, *, wrap: bool) -> tuple[Tensor, Tensor]:
    """
    Return the cells below and above every cell along a spatial axis.

    The cells wrap on a periodic axis (*wrap*). Past an open axis the cell's own value
    stands in (:func:`displaced`).

    Args:
        field: A field of shape ``(B, C, *spatial)``.
        axis: Index of the spatial axis, 0 for the first.
        wrap: If true, the axis is periodic.

    Returns:
        The pair of the cell one below and the cell one above, each of shape
        ``(B, C, *spatial)``.
    """
    dim = 2 + axis
    return displaced(field, dim, -1, wrap=wrap), displaced(field, dim, 1, wrap=wrap)


EXACT_SYMBOL: tuple[Fraction, ...] = (Fraction(1), *(Fraction(0),) * 9)
"""
The symbol ``k`` of the exact derivative.

Entry ``r`` is the coefficient of ``k^(2r+1)``. The weights that match it to ``m`` terms
are the central difference of order ``2m``.
"""

TAN_HALF_SYMBOL: tuple[Fraction, ...] = (
    Fraction(1),
    Fraction(1, 12),
    Fraction(1, 120),
    Fraction(17, 20160),
    Fraction(31, 362880),
)
"""
The series of the symbol ``2 tan(k / 2)``, which is ``k + k^3 / 12 + ...``.

The second difference of a BGK step has the symbol ``k^2 (1 - k^2 / 12)``. A derivative
with this symbol cancels it to ``O(k^4)`` in the product with the centred difference
``sin k`` of the streaming.
"""


@cache
def derivative_weights(
    points: int, symbol: tuple[Fraction, ...] = EXACT_SYMBOL
) -> tuple[float, ...]:
    """
    Return the weights of a central difference of *points* cells with a given symbol.

    The difference is ``sum_j a_j (f_{i+j} - f_{i-j})``, and its symbol is
    ``2 sum_j a_j sin(j k)``. The ``m = (points - 1) / 2`` weights make the coefficients
    of ``k, k^3, ..., k^(2m-1)`` of that symbol equal to the first ``m`` entries of
    *symbol*. The system is square, and the function solves it exactly in rationals.

    Args:
        points: The number of cells that the difference reads, odd and at least 3.
        symbol: The series of the target symbol. Entry ``r`` is the coefficient of
            ``k^(2r+1)``.

    Returns:
        The weights ``a_1, ..., a_m``, nearest cell first.

    Raises:
        ValueError: If *points* is not odd and at least 3, or if *symbol* has fewer than
            ``m`` entries.
    """
    if points < 3 or points % 2 == 0:
        raise ValueError(
            f"a central difference reads an odd number of cells, got {points}"
        )
    m = (points - 1) // 2
    if len(symbol) < m:
        raise ValueError(
            f"{points} points need {m} entries of the symbol, got {len(symbol)}"
        )
    return solve_exactly(
        [
            [
                Fraction(2 * j ** (2 * r + 1) * (-1) ** r, math.factorial(2 * r + 1))
                for j in range(1, m + 1)
            ]
            + [symbol[r]]
            for r in range(m)
        ]
    )


@cache
def second_derivative_weights(points: int) -> tuple[float, ...]:
    """
    Return the weights of a central second difference of *points* cells.

    The difference is ``sum_j b_j (f_{i+j} - 2 f_i + f_{i-j})``, and its symbol is
    ``2 sum_j b_j (cos(j k) - 1)``. The ``m = (points - 1) / 2`` weights make the
    coefficients of ``k^2, k^4, ..., k^(2m)`` of that symbol those of ``-k^2``. The
    function solves the square system exactly in rationals. Three points give ``(1,)``
    and five give ``(4 / 3, -1 / 12)``.

    Args:
        points: The number of cells that the difference reads, odd and at least 3.

    Returns:
        The weights ``b_1, ..., b_m``, nearest cell first.

    Raises:
        ValueError: If *points* is not odd and at least 3.
    """
    if points < 3 or points % 2 == 0:
        raise ValueError(
            f"a central difference reads an odd number of cells, got {points}"
        )
    m = (points - 1) // 2
    return solve_exactly(
        [
            [
                Fraction(2 * j ** (2 * n) * (-1) ** n, math.factorial(2 * n))
                for j in range(1, m + 1)
            ]
            + [Fraction(-1 if n == 1 else 0)]
            for n in range(1, m + 1)
        ]
    )


def solve_exactly(rows: list[list[Fraction]]) -> tuple[float, ...]:
    """
    Solve a square linear system exactly in rationals.

    Args:
        rows: The augmented matrix, ``n`` rows of ``n`` coefficients and the right-hand
            side. The matrix is regular.

    Returns:
        The solution, ``n`` numbers.
    """
    n = len(rows)
    for column in range(n):
        pivot = next(r for r in range(column, n) if rows[r][column] != 0)
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [entry / scale for entry in rows[column]]
        for r in range(n):
            if r != column and rows[r][column] != 0:
                factor = rows[r][column]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[column])]
    return tuple(float(row[n]) for row in rows)


CENTRAL_WEIGHTS: tuple[float, ...] = derivative_weights(3)
"""The weights of the three-point central difference, ``(1 / 2,)``."""

SECOND_CENTRAL_WEIGHTS: tuple[float, ...] = second_derivative_weights(3)
"""The weights of the three-point second difference, ``(1,)``."""


def weighted_difference(
    field: Tensor, weights: Sequence[float], read: Callable[[Tensor, int], Tensor]
) -> Tensor:
    """
    Return ``sum_j a_j (f_{+j} - f_{-j})`` for a *read* of the shifted field.

    Args:
        field: A field of any shape.
        weights: The weights ``a_1, ..., a_m``, nearest cell first.
        read: The function ``read(field, offset)`` that gives *field* at the cell
            ``offset`` away along the axis of the difference.

    Returns:
        The difference, same shape as *field*.
    """
    return reduce(
        torch.add,
        [
            a * (read(field, j) - read(field, -j))
            for j, a in enumerate(weights, start=1)
        ],
    )


def wrapped_read(field: Tensor, offset: int) -> Tensor:
    """
    Return *field* at the cell ``offset`` away along its last dimension, wrapping.

    The last dimension is a periodic line, such as the plane of a face or a ring of
    nodes. A field of any shape has one, so this read has no ``(B, C)`` axes.

    Args:
        field: A field of any shape.
        offset: Signed distance, in cells.

    Returns:
        The displaced field, same shape as *field*.
    """
    return displaced(field, -1, offset, wrap=True)


def weighted_second_difference(
    field: Tensor, weights: Sequence[float], read: Callable[[Tensor, int], Tensor]
) -> Tensor:
    """
    Return ``sum_j b_j (f_{+j} - 2 f + f_{-j})`` for a *read* of the shifted field.

    Args:
        field: A field of any shape.
        weights: The weights ``b_1, ..., b_m``, nearest cell first.
        read: The function ``read(field, offset)`` that gives *field* at the cell
            ``offset`` away along the axis of the difference.

    Returns:
        The difference, same shape as *field*.
    """
    return reduce(
        torch.add,
        [
            b * (read(field, j) - 2.0 * field + read(field, -j))
            for j, b in enumerate(weights, start=1)
        ],
    )


def finite_difference(
    field: Tensor,
    axis: int,
    *,
    wrap: bool,
    weights: Sequence[float] = CENTRAL_WEIGHTS,
    degree: int = 1,
    spacing: float = 1.0,
) -> Tensor:
    """
    Return ``d field / d x_axis`` by a central difference with the given *weights*.

    The cells are *spacing* apart. The difference wraps on a periodic axis (*wrap*). On an
    open axis it reads the ghost of the given *degree* past each edge
    (:func:`displaced`). The default weights are the three-point central difference, which
    with degree 1 is one-sided and first order at the two edge cells. An axis of one cell
    has no variation, and its derivative is zero.

    The caller builds the weights once (:func:`derivative_weights`), so that a compiled
    step does not trace their construction.

    Args:
        field: A field of shape ``(B, C, *spatial)``.
        axis: Index of the spatial axis, 0 for the first.
        wrap: If true, the axis is periodic.
        weights: The weights ``a_1, ..., a_m`` of the difference, nearest cell first.
        degree: The degree of the ghost past an open edge.
        spacing: Distance between cells along the axis. Default 1.0.

    Returns:
        The derivative, same shape as *field*.
    """
    dim = spatial_axis(axis)
    n = field.shape[dim]
    m = len(weights)
    if not wrap and n < 2:
        return torch.zeros_like(field)
    if wrap or n < 4 * m:

        def read(shifted: Tensor, offset: int) -> Tensor:
            return displaced(shifted, dim, offset, wrap=wrap, degree=degree)

        return weighted_difference(field, weights, read) / spacing

    def difference(source: Tensor, first: int, count: int) -> Tensor:
        def read(shifted: Tensor, offset: int) -> Tensor:
            return shifted.narrow(dim, first + offset, count)

        return weighted_difference(source, weights, read)

    # The interior reads slices of the field and the m cells at each edge read a short
    # strip with its ghost: the compiled kernel stays one pass, as torch.gradient is.
    left = torch.cat(
        (
            open_ghost(field, dim, m, right=False, degree=degree),
            field.narrow(dim, 0, 2 * m),
        ),
        dim=dim,
    )
    right = torch.cat(
        (
            field.narrow(dim, n - 2 * m, 2 * m),
            open_ghost(field, dim, m, right=True, degree=degree),
        ),
        dim=dim,
    )
    return (
        torch.cat(
            (
                difference(left, m, m),
                difference(field, m, n - 2 * m),
                difference(right, m, m),
            ),
            dim=dim,
        )
        / spacing
    )


def mirrored(
    field: Tensor,
    solid: Tensor,
    axis: int,
    offset: int,
    *,
    wrap: bool,
    normal: bool = False,
    degree: int = 0,
) -> Tensor:
    """
    Return *field* at the cell ``x + offset e_axis``, mirrored at a wall.

    The read applies to every cell ``x`` and does not return the contents of the solid. A
    read that crosses a wall, which starts at the first solid cell of the ray, takes the
    mirror image about the wall. The wall lies halfway between the last fluid cell and the
    first solid cell. The cell ``k`` cells past the wall is the fluid cell ``k - 1`` cells
    before it. A component along *axis* is odd about a wall, because nothing crosses it.
    Every other quantity read here is even.

    A ray of fluid cells is read as :func:`displaced` says. On an open axis the solid mask
    does not wrap. Past the grid it repeats its edge, so a wall on the rim of an open face
    is not read from the far one.

    Args:
        field: The field to read, shape ``(B, C, *grid)``.
        solid: The solid mask, shape ``(*grid)``. It is true in the cells of a wall.
        axis: The spatial axis of the read.
        offset: The offset in cells. It is ``±1`` or ``±2``.
        wrap: If true, the axis is periodic.
        normal: Whether *field* is a component along *axis*, which is odd about a wall.
        degree: The degree of the ghost past an open edge (:func:`displaced`).

    Returns:
        The field at the offset cell, shape of ``field``.
    """
    side = 1 if offset > 0 else -1
    dim = spatial_axis(axis)
    value = displaced(field, dim, offset, wrap=wrap, degree=degree)
    sign = -1.0 if normal else 1.0
    near = displaced(solid, axis, side, wrap=wrap)
    if abs(offset) == 1:
        # The wall is between x and the cell read, and the image of that cell is x.
        return torch.where(near, sign * field, value)
    # The wall is between x + side and x + 2 side, and the image is x + side. Otherwise
    # it is between x and x + side, and the image of x + 2 side is x - side.
    value = torch.where(
        displaced(solid, axis, offset, wrap=wrap) & ~near,
        sign * displaced(field, dim, side, wrap=wrap),
        value,
    )
    return torch.where(near, sign * displaced(field, dim, -side, wrap=wrap), value)


def gradient(
    field: Tensor, *, periodic: Sequence[bool], spacing: Sequence[float]
) -> Tensor:
    """
    Return the gradient of a scalar field.

    Args:
        field: A scalar field, shape ``(B, 1, *spatial)``.
        periodic: One flag for each spatial axis. True means the axis is periodic.
        spacing: One cell spacing for each spatial axis.

    Returns:
        The gradient, shape ``(B, D, *spatial)``, with one channel for each spatial
        axis.
    """
    return torch.cat(
        [
            finite_difference(field, axis, wrap=wraps, spacing=dx)
            for axis, (wraps, dx) in enumerate(zip(periodic, spacing, strict=True))
        ],
        dim=1,
    )


def jacobian(
    vector: Tensor, *, periodic: Sequence[bool], spacing: Sequence[float]
) -> Tensor:
    """
    Return the gradient of a vector field.

    Args:
        vector: A vector field, shape ``(B, D, *spatial)``.
        periodic: One flag for each spatial axis. True means the axis is periodic.
        spacing: One cell spacing for each spatial axis.

    Returns:
        The gradient, shape ``(B, D, D, *spatial)``, with ``[:, i, j] = d u_i / d x_j``.
    """
    return torch.stack(
        [
            gradient(vector[:, i : i + 1], periodic=periodic, spacing=spacing)
            for i in range(vector.shape[1])
        ],
        dim=1,
    )


def central_partials(
    field: Tensor, *, periodic: Sequence[bool], spacing: Sequence[float]
) -> Partials:
    """
    Return a function that gives the partials of a field by central differences.

    The function takes each partial when it is asked for.

    Args:
        field: A field of shape ``(B, C, *spatial)``.
        periodic: One flag for each spatial axis. True means the axis is periodic.
        spacing: One cell spacing for each spatial axis.

    Returns:
        A function ``partial(i, j)`` that returns ``∂_i field_j``, shape
        ``(B, 1, *spatial)``.
    """

    def partial(i: int, j: int) -> Tensor:
        return finite_difference(
            field[:, j : j + 1], i, wrap=periodic[i], spacing=spacing[i]
        )

    return partial


def divergence(partial: Partials, dim: int) -> Tensor:
    """
    Return the divergence of a field from its partial derivatives.

    Args:
        partial: A function ``partial(i, j)`` that returns ``∂_i u_j``, shape
            ``(B, 1, *spatial)``.
        dim: The number of dimensions of the field.

    Returns:
        The divergence, shape ``(B, 1, *spatial)``.
    """
    return torch.stack([partial(axis, axis) for axis in range(dim)]).sum(dim=0)


def curl(partial: Partials, dim: int) -> Tensor:
    """
    Return the curl of a field from its partial derivatives.

    The result is the out-of-plane component ``∂_0 u_1 - ∂_1 u_0`` in 2-D, one channel,
    and the three components in 3-D.

    Args:
        partial: A function ``partial(i, j)`` that returns ``∂_i u_j``, shape
            ``(B, 1, *spatial)``.
        dim: The number of dimensions of the field, 2 or 3.

    Returns:
        The curl, shape ``(B, 1, *spatial)`` in 2-D and ``(B, 3, *spatial)`` in 3-D.

    Raises:
        ValueError: If *dim* is not 2 or 3.
    """
    if dim == 2:
        return partial(0, 1) - partial(1, 0)
    if dim == 3:
        return torch.cat(
            [
                partial(1, 2) - partial(2, 1),
                partial(2, 0) - partial(0, 2),
                partial(0, 1) - partial(1, 0),
            ],
            dim=1,
        )
    raise ValueError(f"Cannot take a curl in {dim} dimensions")


def face_sides(field: Tensor, dim: int, *, wrap: bool) -> tuple[Tensor, Tensor]:
    """
    Return the cell below and the cell above each face along a dimension.

    There are ``n + 1`` faces, and the first is the one below cell 0. The cells wrap on
    a periodic axis (*wrap*). Past an open axis the edge cell's own value stands in, the
    ghost that a face of the finite-volume step has there (:func:`displaced`).

    Args:
        field: The cell-centred field.
        dim: The dimension along which the faces lie in sequence.
        wrap: If true, the axis is periodic.

    Returns:
        The pair of the cell below and the cell above, each with ``n + 1`` entries along
        *dim*.
    """
    n = field.shape[dim]
    first, last = field.narrow(dim, 0, 1), field.narrow(dim, n - 1, 1)
    below = torch.cat((last if wrap else first, field), dim=dim)
    above = torch.cat((field, first if wrap else last), dim=dim)
    return below, above
