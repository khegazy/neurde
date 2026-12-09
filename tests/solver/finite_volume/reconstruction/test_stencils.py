# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The candidate stencils of a TENO scheme, generated exactly.

The tests compare `neurde/solver/finite_volume/reconstruction/stencils.py` with the formulas of
[@Takagi2023, Sec. 2.2].
"""

from __future__ import annotations

from fractions import Fraction

import pytest
from neurde.solver.finite_volume.reconstruction import stencils

FACE = Fraction(1, 2)


def f(*numerators: int, over: int = 1) -> tuple[Fraction, ...]:
    return tuple(Fraction(n, over) for n in numerators)


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        (5, [(-1, 1), (0, 2), (-2, 0)]),
        (6, [(-1, 1), (0, 2), (-2, 0), (0, 3)]),
        (7, [(-1, 1), (0, 2), (-2, 0), (0, 3), (-3, 0)]),
        (8, [(-1, 1), (0, 2), (-2, 0), (0, 3), (-3, 0), (0, 4)]),
    ],
)
def test_the_candidate_stencils_are_the_paper_s_with_growing_width(
    points: int, expected: list[tuple[int, int]]
) -> None:
    """
    Three of width three, then a downwind and an upwind one of each larger width.

    This is [@Takagi2023, Eq. 2.8 and Fig. 1]. The last of an even scheme is only
    downwind.
    """
    assert list(stencils.stencils(points)) == expected


@pytest.mark.parametrize(
    ("points", "full"),
    [(5, (-2, 2)), (6, (-2, 3)), (7, (-3, 3)), (8, (-3, 4)), (9, (-4, 4))],
)
def test_the_candidates_together_cover_the_points_of_the_scheme(
    points: int, full: tuple[int, int]
) -> None:
    assert stencils.full_stencil(points) == full
    cells = {o for low, high in stencils.stencils(points) for o in range(low, high + 1)}
    assert cells == set(range(full[0], full[1] + 1))


@pytest.mark.parametrize(
    ("stencil", "numerators", "over"),
    [
        ((-1, 1), (-1, 5, 2), 6),
        ((0, 2), (2, 5, -1), 6),
        ((-2, 0), (2, -7, 11), 6),
        ((0, 3), (3, 13, -5, 1), 12),
        ((-3, 0), (-3, 13, -23, 25), 12),
        ((0, 4), (12, 77, -43, 17, -3), 60),
    ],
)
def test_the_value_of_a_candidate_at_the_face_is_the_formula_of_the_paper(
    stencil: tuple[int, int], numerators: tuple[int, ...], over: int
) -> None:
    """
    The value of a candidate at the face is the formula of the paper.

    The formula is [@Takagi2023, Eq. 2.15].
    """
    assert stencils.coefficients(stencil, FACE) == f(*numerators, over=over)


@pytest.mark.parametrize(
    ("points", "numerators", "over"),
    [
        (5, (6, 3, 1), 10),
        (6, (9, 6, 1, 4), 20),
        (8, (30, 18, 4, 12, 1, 5), 70),
    ],
)
def test_the_linear_weights_at_the_face_are_the_paper_s(
    points: int, numerators: tuple[int, ...], over: int
) -> None:
    """
    The linear weights of ``TENO5``, ``TENO6`` and ``TENO8`` at the face.

    The weights make the candidates the polynomial through all the cells
    ([@Takagi2023, Sec. 2.2.4]). ``TENO5`` is that of [@Fu2016].
    """
    assert stencils.linear_weights(points) == f(*numerators, over=over)


@pytest.mark.parametrize("points", [5, 6, 7, 8, 9, 10])
def test_the_linear_weights_at_any_position_sum_to_one(points: int) -> None:
    for x in (Fraction(-1, 2), Fraction(-1, 7), Fraction(0), Fraction(1, 3), FACE):
        assert sum(stencils.linear_weights(points, x)) == 1


@pytest.mark.parametrize("points", [5, 6, 7, 8, 9])
def test_the_linear_weights_are_positive_at_the_face(points: int) -> None:
    assert all(weight > 0 for weight in stencils.linear_weights(points))


def test_the_smoothness_of_a_three_cell_stencil_is_jiang_and_shu_s() -> None:
    matrix = stencils.smoothness((-1, 1))
    values = [Fraction(3), Fraction(-2), Fraction(7)]

    beta = sum(values[i] * matrix[i][j] * values[j] for i in range(3) for j in range(3))

    a, b, c = values
    assert (
        beta == Fraction(13, 12) * (a - 2 * b + c) ** 2 + Fraction(1, 4) * (a - c) ** 2
    )


@pytest.mark.parametrize(
    ("stencil", "diagonal", "over"),
    [
        ((0, 3), (2107, 11003, 7043, 547), 240),
        ((0, 4), (107918, 1020563, 1521393, 482963, 22658), 5040),
        ((-2, 3), (271779,), 120960),
    ],
)
def test_the_smoothness_of_wider_stencils_has_the_coefficients_of_eq_2_16_and_2_17(
    stencil: tuple[int, int], diagonal: tuple[int, ...], over: int
) -> None:
    """The squared averages of the end cells (the leading entries of ``beta_{3,4}``,
    ``beta_{5,5}`` and ``beta_6``) and, for ``beta_{3,4}``, its cross terms."""
    matrix = stencils.smoothness(stencil)

    assert tuple(matrix[i][i] * over for i in range(len(diagonal))) == f(*diagonal)
    if stencil == (0, 3):
        assert matrix[0][1] * 2 * over == -9402
        assert matrix[1][2] * 2 * over == -17246


@pytest.mark.parametrize("stencil", [(-1, 1), (0, 3), (-2, 3), (-3, 4)])
def test_the_smoothness_of_a_constant_is_zero(stencil: tuple[int, int]) -> None:
    """The matrix annihilates a constant, which is what lets the scheme use
    differences."""
    matrix = stencils.smoothness(stencil)

    for row in matrix:
        assert sum(row) == 0


def test_a_scheme_of_fewer_than_five_points_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 5"):
        stencils.stencils(4)
