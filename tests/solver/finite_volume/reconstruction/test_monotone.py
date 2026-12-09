# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The MP profile of any odd order (`neurde/solver/finite_volume/reconstruction/monotone.py`)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
import torch
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.reconstruction.edges import mp_limit
from neurde.solver.finite_volume.reconstruction.monotone import (
    kernel_cache,
    monotone_profile,
)
from neurde.solver.finite_volume.reconstruction.teno import polynomial_terms
from neurde.utils.compile import compile_scope
from tests.support.assertions import ATOL, RTOL
from tests.support.mp_oracle import mp_limit_face

POINTS = [5, 7, 9]


def sine_cells(points: int, n: int, shift: float) -> list[torch.Tensor]:
    """The averages of ``sin(2 pi x)`` over the ``points`` cells of width ``1 / n``
    around a cell centred at ``shift / n``."""
    h = 1.0 / n
    primitive = lambda x: -torch.cos(2 * math.pi * x) / (2 * math.pi)  # noqa: E731
    centre = torch.tensor([shift * h], dtype=torch.float64)
    return [
        (primitive(centre + (k + 0.5) * h) - primitive(centre + (k - 0.5) * h)) / h
        for k in range(-(points // 2), points // 2 + 1)
    ]


def jump(
    points: int, at: int, low: float = 0.0, high: float = 1.0
) -> list[torch.Tensor]:
    """A step between the cell ``at - 1`` and the cell ``at`` of the window."""
    return [
        torch.tensor([low if k < at else high], dtype=torch.float64)
        for k in range(points)
    ]


@pytest.mark.parametrize("shift_cells", [0.0, 0.25])
@pytest.mark.parametrize("points", POINTS)
def test_the_profile_converges_at_the_order_of_the_scheme_inside_the_cell(
    points: int, shift_cells: float
) -> None:
    """On a resolved sine, at a zero (``shift_cells = 0``) and at the extremum (``0.25`` of a
    period: where a monotone limit would clip), the constraint changes nothing and the profile
    is the polynomial through the cells: of order ``K`` at the face and in the middle of the
    cell."""
    for position in (-0.5, 0.3, 0.5):
        errors = []
        for n in (16, 32):
            shift = shift_cells * n
            profile = monotone_profile(sine_cells(points, n, shift), points)
            exact = torch.sin(
                torch.tensor(
                    [2 * math.pi * (shift + position) / n], dtype=torch.float64
                )
            )
            errors.append(float((profile.at(position) - exact).abs()))

        assert math.log2(errors[0] / errors[1]) > points - 1.0, (position, errors)


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_is_the_polynomial_where_the_constraint_changes_nothing(
    points: int,
) -> None:
    cells = sine_cells(points, 16, 1.0)
    terms = polynomial_terms(cells, points)

    profile = monotone_profile(cells, points)

    for got, want in zip(
        (profile.slope, profile.curvature, *profile.higher), terms, strict=True
    ):
        torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("points", POINTS)
@pytest.mark.parametrize("at", [1, 2, 3])
def test_the_values_at_the_faces_are_the_limited_values_of_the_polynomial(
    points: int, at: int
) -> None:
    """Across a jump the face values are the polynomial's, brought by the constraint to what
    the five cells around the face allow: the high face from the cells in order, the low
    face from the cells in reverse."""
    radius = points // 2
    cells = jump(points, radius + at - 1)
    polynomial = monotone_profile(
        [torch.zeros(1, dtype=torch.float64) + c for c in cells], points
    )
    terms = polynomial_terms(cells, points)
    around = cells[radius - 2 : radius + 3]
    base = type(polynomial)(cells[radius], terms[0], terms[1], tuple(terms[2:]))

    torch.testing.assert_close(
        polynomial.at(0.5), mp_limit_face(base.at(0.5), around), rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        polynomial.at(-0.5),
        mp_limit_face(base.at(-0.5), around[::-1]),
        rtol=RTOL,
        atol=ATOL,
    )


def test_the_two_faces_of_a_cell_are_the_constraint_on_each_with_the_curvature_shared() -> (
    None
):
    generator = torch.Generator().manual_seed(11)
    cells = [
        torch.randn(64, generator=generator, dtype=torch.float64) for _ in range(5)
    ]
    cells[2] = cells[2] + 3.0 * (torch.rand(64, generator=generator) > 0.5)
    high = cells[2] + 0.5 * torch.randn(64, generator=generator, dtype=torch.float64)
    low = cells[2] + 0.5 * torch.randn(64, generator=generator, dtype=torch.float64)

    got_high, got_low = mp_limit(high, low, cells)

    torch.testing.assert_close(
        got_high, mp_limit_face(high, cells), rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        got_low, mp_limit_face(low, cells[::-1]), rtol=RTOL, atol=ATOL
    )
    assert bool((got_high != high).any()) and bool((got_low != low).any())


@pytest.mark.parametrize("points", POINTS)
@pytest.mark.parametrize("at", [1, 2, 3, 4])
def test_a_jump_makes_no_face_value_outside_the_range_of_the_cells(
    points: int, at: int
) -> None:
    profile = monotone_profile(jump(points, points // 2 + at - 2, 0.0, 1.0), points)

    for face in (-0.5, 0.5):
        value = profile.at(face)
        assert float(value.min()) >= -ATOL
        assert float(value.max()) <= 1.0 + ATOL


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_has_the_average_of_the_cell(points: int) -> None:
    generator = torch.Generator().manual_seed(points)
    cells = [
        torch.randn(8, generator=generator, dtype=torch.float64) for _ in range(points)
    ]

    profile = monotone_profile(cells, points)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.5), cells[points // 2], rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_of_the_reversed_cells_is_the_mirror_image_of_the_profile(
    points: int,
) -> None:
    generator = torch.Generator().manual_seed(points)
    cells = [
        torch.randn(8, generator=generator, dtype=torch.float64) for _ in range(points)
    ]

    forward = monotone_profile(cells, points)
    backward = monotone_profile(cells[::-1], points).mirrored()

    for x in (-0.5, -0.2, 0.4):
        torch.testing.assert_close(forward.at(x), backward.at(x), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("points", [3, 4, 6, 8])
def test_a_scheme_of_an_even_number_of_points_or_fewer_than_five_is_refused(
    points: int,
) -> None:
    with pytest.raises(ValueError, match="odd"):
        build_reconstruction(f"mp{points}")


def test_a_window_of_the_wrong_width_is_refused() -> None:
    with pytest.raises(ValueError, match="reads 7 cells"):
        monotone_profile([torch.zeros(1)] * 5, 7)


@pytest.mark.compile
@pytest.mark.parametrize("points", POINTS)
def test_the_compiled_profile_matches_the_eager_one_across_a_jump(points: int) -> None:
    generator = torch.Generator().manual_seed(points)
    cells: Sequence[torch.Tensor] = [
        torch.randn(4, 30, generator=generator, dtype=torch.float64)
        + 3.0 * (k > points // 2)
        for k in range(points)
    ]
    kernel_cache.clear()
    eager = monotone_profile(cells, points)

    with compile_scope(True):
        compiled = monotone_profile(cells, points)

    assert len(kernel_cache) == 1
    for x in (-0.5, -0.2, 0.0, 0.5):
        torch.testing.assert_close(compiled.at(x), eager.at(x), rtol=RTOL, atol=ATOL)
