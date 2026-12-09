# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/utils/differences.py`: the finite differences of the forcing, the subgrid
closures, the finite-volume step and the shallow-water correction, and the reads of a
wall, on a ``(B, C, *spatial)`` field."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.utils.differences import (
    EXACT_SYMBOL,
    TAN_HALF_SYMBOL,
    central_partials,
    curl,
    derivative_weights,
    displaced,
    divergence,
    finite_difference,
    gradient,
    jacobian,
    mirrored,
    neighbours,
    second_derivative_weights,
    weighted_difference,
    weighted_second_difference,
    wrapped_read,
)

N = 32


def wave(spacing: float) -> torch.Tensor:
    """``sin(2 pi x / L) cos(2 pi y / L)`` on an ``N x N`` periodic box of side ``N *
    spacing``, ``(1, 1, N, N)``."""
    k = 2.0 * math.pi / (N * spacing)
    x = torch.arange(N, dtype=torch.float64) * spacing
    return (torch.sin(k * x).view(N, 1) * torch.cos(k * x).view(1, N))[None, None]


def test_a_periodic_central_difference_of_a_mode_has_the_symbol_sin_k_over_dx() -> None:
    """``(f_{i+1} - f_{i-1}) / 2 dx`` of ``e^{ikx}`` is ``i sin(k dx) / dx``, exact to
    roundoff, and the wrap closes the box."""
    spacing = 0.25
    k = 2.0 * math.pi / (N * spacing)
    field = wave(spacing)

    got = finite_difference(field, 0, wrap=True, spacing=spacing)

    x = torch.arange(N, dtype=torch.float64) * spacing
    expected = (
        math.sin(k * spacing)
        / spacing
        * torch.cos(k * x).view(N, 1)
        * torch.cos(k * x).view(1, N)
    )
    torch.testing.assert_close(got, expected[None, None], rtol=1e-12, atol=1e-13)


def test_an_open_axis_is_one_sided_at_its_two_edges_and_central_inside() -> None:
    field = (
        (torch.arange(N, dtype=torch.float64) ** 2).view(1, 1, N, 1).expand(1, 1, N, 3)
    )

    got = finite_difference(field, 0, wrap=False, spacing=2.0)

    # f = i^2 on cells 2 apart: central 2i / 2 = i inside; one-sided (f1 - f0) / 2 and
    # (f_{N-1} - f_{N-2}) / 2 at the edges.
    assert float(got[0, 0, 0, 0]) == pytest.approx(0.5)
    assert float(got[0, 0, -1, 0]) == pytest.approx((2 * N - 3) / 2.0)
    torch.testing.assert_close(
        got[0, 0, 1:-1, 0], torch.arange(1, N - 1, dtype=torch.float64)
    )


def test_the_gradient_of_a_scalar_is_one_difference_per_axis() -> None:
    field = wave(1.0)

    got = gradient(field, periodic=(True, True), spacing=(1.0, 1.0))

    assert got.shape == (1, 2, N, N)
    torch.testing.assert_close(got[:, :1], finite_difference(field, 0, wrap=True))
    torch.testing.assert_close(got[:, 1:], finite_difference(field, 1, wrap=True))


def test_the_jacobian_of_a_vector_is_its_gradients_by_component() -> None:
    """``[:, i, j] = d u_i / d x_j``: the entry the strain and the vorticity are built
    from."""
    vector = torch.cat([wave(1.0), 2.0 * wave(1.0).transpose(2, 3)], dim=1)

    got = jacobian(vector, periodic=(True, True), spacing=(1.0, 1.0))

    assert got.shape == (1, 2, 2, N, N)
    torch.testing.assert_close(
        got[:, 1, :1], finite_difference(vector[:, 1:], 0, wrap=True)
    )
    torch.testing.assert_close(
        got[:, 0, 1:], finite_difference(vector[:, :1], 1, wrap=True)
    )


def test_an_axis_of_one_cell_has_no_gradient() -> None:
    field = torch.ones(1, 1, 1, 5, dtype=torch.float64)

    assert not finite_difference(field, 0, wrap=False).any()


def test_the_neighbours_of_a_cell_are_the_cells_below_and_above_it() -> None:
    field = torch.arange(4.0).view(1, 1, 4, 1).expand(2, 3, 4, 2)

    open_below, open_above = neighbours(field, 0, wrap=False)
    wrapped_below, wrapped_above = neighbours(field, 0, wrap=True)

    assert open_below[0, 0, :, 0].tolist() == [0.0, 0.0, 1.0, 2.0]
    assert open_above[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 3.0]
    assert wrapped_below[0, 0, :, 0].tolist() == [3.0, 0.0, 1.0, 2.0]
    assert wrapped_above[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]


def test_a_partial_is_an_entry_of_the_jacobian() -> None:
    """``partial(i, j) = d u_j / d x_i``, taken when it is asked for."""
    vector = torch.cat([wave(1.0), 2.0 * wave(1.0).transpose(2, 3)], dim=1)
    partial = central_partials(vector, periodic=(True, True), spacing=(1.0, 1.0))
    full = jacobian(vector, periodic=(True, True), spacing=(1.0, 1.0))

    for i in range(2):
        for j in range(2):
            torch.testing.assert_close(partial(i, j), full[:, j, i : i + 1])


def test_the_divergence_is_the_trace_of_the_jacobian() -> None:
    torch.manual_seed(0)
    for dim in (1, 2, 3):
        vector = torch.randn(1, dim, *[6] * dim, dtype=torch.float64)
        spacing = tuple(0.5 + 0.25 * axis for axis in range(dim))
        partial = central_partials(vector, periodic=(True,) * dim, spacing=spacing)
        full = jacobian(vector, periodic=(True,) * dim, spacing=spacing)

        got = divergence(partial, dim)

        want = sum(full[:, axis, axis : axis + 1] for axis in range(dim))
        torch.testing.assert_close(got, want)


def test_the_curl_is_the_antisymmetric_part_of_the_jacobian() -> None:
    """One out-of-plane channel in two dimensions, the three components in three."""
    torch.manual_seed(0)
    for dim in (2, 3):
        vector = torch.randn(1, dim, *[6] * dim, dtype=torch.float64)
        spacing = tuple(0.5 + 0.25 * axis for axis in range(dim))
        partial = central_partials(vector, periodic=(True,) * dim, spacing=spacing)
        full = jacobian(vector, periodic=(True,) * dim, spacing=spacing)

        got = curl(partial, dim)

        def d(u: int, x: int) -> torch.Tensor:
            return full[:, u, x : x + 1]

        if dim == 2:
            want = d(1, 0) - d(0, 1)
        else:
            want = torch.cat(
                [d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)], dim=1
            )
        torch.testing.assert_close(got, want)


def test_there_is_no_curl_on_a_line() -> None:
    partial = central_partials(
        torch.zeros(1, 1, 4, dtype=torch.float64), periodic=(True,), spacing=(1.0,)
    )

    with pytest.raises(ValueError, match="curl in 1 dimensions"):
        curl(partial, 1)


@pytest.mark.parametrize("offset", (-4, -1, 1, 2, 9))
@pytest.mark.parametrize("wrap", (True, False))
def test_a_displaced_field_reads_the_cell_an_offset_away_wrapped_or_held_at_its_edge(
    offset: int, wrap: bool
) -> None:
    """``i + offset`` along the axis, past the grid wrapping (a periodic axis) or
    holding the edge value (an open one), for an offset of any size."""
    n = 5
    field = torch.arange(3 * n * 2, dtype=torch.float64).reshape(3, n, 2)

    got = displaced(field, 1, offset, wrap=wrap)

    cells = torch.arange(n) + offset
    source = cells % n if wrap else cells.clamp(0, n - 1)
    assert torch.equal(got, field[:, source])


def test_a_zero_offset_is_the_field_itself() -> None:
    field = torch.randn(2, 3)

    assert displaced(field, 1, 0, wrap=False) is field


def polynomial(coefficients: list[float], x: torch.Tensor) -> torch.Tensor:
    """``sum c_p x^p`` by Horner's rule."""
    result = torch.zeros_like(x)
    for coefficient in reversed(coefficients):
        result = result * x + coefficient
    return result


@pytest.mark.parametrize("degree", (1, 2, 3))
@pytest.mark.parametrize("offset", (-2, -1, 1, 2))
def test_a_ghost_of_a_degree_reads_a_polynomial_of_that_degree_exactly(
    degree: int, offset: int
) -> None:
    """Past the edge of an open axis the read is the polynomial through the ``degree +
    1`` cells at the edge, so a field that is one is read exactly there, at both ends;
    inside the grid the read is the cell an offset away, as it is without a ghost."""
    n = 8
    x = torch.arange(n, dtype=torch.float64)
    coefficients = [0.7, -1.3, 0.4, 0.05][: degree + 1]
    field = polynomial(coefficients, x).view(1, n, 1)

    got = displaced(field, 1, offset, wrap=False, degree=degree)

    expected = polynomial(coefficients, x + offset).view(1, n, 1)
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)


def test_a_ghost_of_degree_zero_is_the_edge_repeated_and_a_periodic_axis_has_none() -> (
    None
):
    field = torch.arange(5, dtype=torch.float64).view(1, 5, 1) ** 2

    repeated = displaced(field, 1, 2, wrap=False, degree=0)
    wrapped = displaced(field, 1, 2, wrap=True, degree=2)

    assert torch.equal(repeated, displaced(field, 1, 2, wrap=False))
    assert torch.equal(wrapped, displaced(field, 1, 2, wrap=True))


def test_a_ghost_needs_as_many_cells_as_its_degree_asks_for() -> None:
    with pytest.raises(ValueError, match="needs 3 cells"):
        displaced(torch.zeros(1, 2, 1), 1, 1, wrap=False, degree=2)


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        (3, (1 / 2,)),
        (5, (2 / 3, -1 / 12)),
        (7, (3 / 4, -3 / 20, 1 / 60)),
    ],
)
def test_the_exact_symbol_gives_the_central_difference_of_order_two_m(
    points: int, expected: tuple[float, ...]
) -> None:
    assert derivative_weights(points, EXACT_SYMBOL) == pytest.approx(
        expected, abs=1e-15
    )


def test_the_tan_half_symbol_gives_the_five_point_weights_of_the_correction() -> None:
    assert derivative_weights(5, TAN_HALF_SYMBOL) == pytest.approx(
        (3 / 4, -1 / 8), abs=1e-15
    )


@pytest.mark.parametrize("points", [3, 5, 7, 9])
@pytest.mark.parametrize("symbol", ["exact", "tan_half"])
def test_the_weights_match_their_symbol_to_the_order_that_the_points_allow(
    points: int, symbol: str
) -> None:
    """
    The error of ``2 sum_j a_j sin(j k)`` against the target falls as ``k^points``:

    halving ``k`` divides it by ``2^points``.
    """
    series = EXACT_SYMBOL if symbol == "exact" else TAN_HALF_SYMBOL
    weights = derivative_weights(points, series)

    def error(k: float) -> float:
        target = k if symbol == "exact" else 2.0 * math.tan(k / 2.0)
        taken = 2.0 * sum(a * math.sin(j * k) for j, a in enumerate(weights, start=1))
        return abs(taken - target)

    ratio = error(0.2) / error(0.1)

    assert ratio == pytest.approx(2.0**points, rel=0.15)


@pytest.mark.parametrize("points", [2, 4, 1])
def test_a_difference_of_an_even_number_of_points_is_refused(points: int) -> None:
    with pytest.raises(ValueError, match="odd number of cells"):
        derivative_weights(points)


def test_a_symbol_with_too_few_terms_is_refused() -> None:
    with pytest.raises(ValueError, match="entries of the symbol"):
        derivative_weights(7, TAN_HALF_SYMBOL[:2])


@pytest.mark.parametrize(
    ("points", "degree", "polynomial_degree"), [(3, 2, 2), (5, 2, 2), (7, 3, 3)]
)
def test_a_ghost_of_the_degree_of_the_polynomial_gives_its_derivative_at_every_cell(
    points: int, degree: int, polynomial_degree: int
) -> None:
    """The interior difference is exact on the polynomial, and the ghost past an open
    edge continues it, so the edge cells are exact too."""
    n = 16
    x = torch.arange(n, dtype=torch.float64) / n
    coefficients = [0.7, -1.3, 0.9, 0.4][: polynomial_degree + 1]
    values = sum(
        (c * x**p for p, c in enumerate(coefficients)), start=torch.zeros_like(x)
    )
    exact = (
        sum(
            (p * c * x ** (p - 1) for p, c in enumerate(coefficients) if p),
            start=torch.zeros_like(x),
        )
        / n
    )
    field = values.view(1, 1, n, 1).expand(1, 1, n, 3).clone()

    got = finite_difference(
        field, 0, wrap=False, weights=derivative_weights(points), degree=degree
    )

    torch.testing.assert_close(got[0, 0, :, 0], exact, rtol=0, atol=1e-11)


def test_a_wall_reads_the_mirror_image_of_the_fluid() -> None:
    """The ray from a cell that meets a wall reads the fluid reflected about it (the
    wall is halfway to the first solid cell); a normal component is odd about the
    wall."""
    solid = torch.zeros(9, 3, dtype=torch.bool)
    solid[0] = True
    solid[8] = True
    field = torch.arange(9 * 3, dtype=torch.float64).reshape(1, 1, 9, 3)

    def at(offset: int, cell: int, *, normal: bool = False) -> torch.Tensor:
        return mirrored(field, solid, 0, offset, wrap=True, normal=normal)[0, 0, cell]

    torch.testing.assert_close(at(-1, 1), field[0, 0, 1])
    torch.testing.assert_close(at(-1, 1, normal=True), -field[0, 0, 1])
    torch.testing.assert_close(at(-2, 1), field[0, 0, 2])
    torch.testing.assert_close(at(-2, 2), field[0, 0, 1])
    torch.testing.assert_close(at(1, 7), field[0, 0, 7])
    torch.testing.assert_close(at(2, 6), field[0, 0, 7])
    torch.testing.assert_close(at(2, 7), field[0, 0, 6])
    torch.testing.assert_close(at(-2, 4), field[0, 0, 2])
    torch.testing.assert_close(at(2, 4, normal=True), field[0, 0, 6])


def test_a_wall_on_the_far_rim_of_an_open_axis_is_not_read_across_the_grid() -> None:
    """Reading past the low face the cell repeats itself (even), as it does with no wall
    on the grid; a mask that wrapped would see the wall on the high rim and mirror the
    normal velocity (odd) instead."""
    solid = torch.zeros(6, 3, dtype=torch.bool)
    solid[-1] = True
    field = (
        torch.arange(1, 7, dtype=torch.float64).reshape(1, 1, 6, 1).expand(1, 1, 6, 3)
    )

    read = mirrored(field, solid, 0, -1, wrap=False, normal=True)

    torch.testing.assert_close(read[0, 0, 0], field[0, 0, 0])


@pytest.mark.parametrize(("points", "degree"), [(3, 0), (3, 1), (5, 2), (7, 3)])
@pytest.mark.parametrize("n", [4, 11, 12, 13, 40])
def test_an_open_axis_differs_as_the_reads_of_the_displaced_field_do(
    points: int, degree: int, n: int
) -> None:
    """The interior and the strips at the edges of a long axis give the same field as
    one read of the displaced field for each offset, and an axis that is too short for
    the strips takes the reads."""
    weights = derivative_weights(points)
    generator = torch.Generator().manual_seed(n)
    field = torch.randn(2, 3, n, 5, generator=generator, dtype=torch.float64)

    def read(shifted: torch.Tensor, offset: int) -> torch.Tensor:
        return displaced(shifted, 2, offset, wrap=False, degree=degree)

    expected = weighted_difference(field, weights, read) / 0.5
    got = finite_difference(
        field, 0, wrap=False, weights=weights, degree=degree, spacing=0.5
    )

    torch.testing.assert_close(got, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        (3, (1.0,)),
        (5, (4 / 3, -1 / 12)),
        (7, (3 / 2, -3 / 20, 1 / 90)),
    ],
)
def test_the_second_difference_weights_are_the_central_ones(
    points: int, expected: tuple[float, ...]
) -> None:
    assert second_derivative_weights(points) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("points", [3, 5, 7, 9])
def test_the_second_difference_matches_minus_k_squared_to_the_order_of_its_points(
    points: int,
) -> None:
    """The error of ``2 sum_j b_j (cos(j k) - 1)`` against ``-k^2`` falls as
    ``k^(points + 1)``."""
    weights = second_derivative_weights(points)

    def error(k: float) -> float:
        taken = 2.0 * sum(
            b * (math.cos(j * k) - 1.0) for j, b in enumerate(weights, start=1)
        )
        return abs(taken + k * k)

    assert error(0.4) / error(0.2) == pytest.approx(2.0 ** (points + 1), rel=0.2)


@pytest.mark.parametrize("points", [2, 4])
def test_a_second_difference_of_an_even_number_of_points_is_refused(
    points: int,
) -> None:
    with pytest.raises(ValueError, match="odd number of cells"):
        second_derivative_weights(points)


def test_the_wrapped_read_and_the_second_difference_of_a_ring_are_the_roll_forms() -> (
    None
):
    generator = torch.Generator().manual_seed(3)
    field = torch.randn(3, 2, 9, generator=generator, dtype=torch.float64)

    first = weighted_difference(field, derivative_weights(3), wrapped_read)
    second = weighted_second_difference(
        field, second_derivative_weights(3), wrapped_read
    )

    torch.testing.assert_close(
        first, 0.5 * (field.roll(-1, -1) - field.roll(1, -1)), rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        second, field.roll(-1, -1) - 2.0 * field + field.roll(1, -1), rtol=0, atol=1e-15
    )
