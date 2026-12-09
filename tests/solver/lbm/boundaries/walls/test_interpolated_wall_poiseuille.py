# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Interpolated bounce-back of each degree on a flow with an exact answer: Poiseuille
flow between walls a fraction of a cell off the grid.

Halfway bounce-back puts a wall at the mid-link whatever the geometry, which is a
tenth of the flow wrong a quarter of a cell off. Interpolating along the link puts
the wall where it is; the second-order error that remains is the wall position the
BGK collision gives the flow, which no degree of interpolation removes.
"""

from __future__ import annotations

import math

import pytest
from tests.support.poiseuille import poiseuille_error

TAU = 1.0
QUARTER = 0.25


def order(degree: int | None, q: float, rows: int) -> float:
    coarse = poiseuille_error(degree=degree, q=q, tau=TAU, fluid=rows)[0]
    fine = poiseuille_error(degree=degree, q=q, tau=TAU, fluid=2 * rows)[0]
    return math.log2(coarse / fine)


def test_interpolating_along_the_link_puts_the_wall_where_it_is() -> None:
    halfway = poiseuille_error(degree=None, q=QUARTER, tau=TAU, fluid=12)[0]
    linear = poiseuille_error(degree=1, q=QUARTER, tau=TAU, fluid=12)[0]
    quadratic = poiseuille_error(degree=2, q=QUARTER, tau=TAU, fluid=12)[0]

    assert halfway > 4 * linear
    assert quadratic < linear


@pytest.mark.parametrize("degree", [1, 2])
def test_an_interpolated_wall_converges_at_second_order(degree: int) -> None:
    assert 1.8 < order(degree, QUARTER, 6) < 2.4
    assert 1.8 < order(degree, QUARTER, 12) < 2.4


def test_every_degree_is_halfway_bounce_back_for_a_wall_at_the_mid_link() -> None:
    halfway = poiseuille_error(degree=None, q=0.5, tau=TAU, fluid=8)
    for degree in (1, 2, 3):
        assert poiseuille_error(
            degree=degree, q=0.5, tau=TAU, fluid=8
        ) == pytest.approx(halfway, rel=1e-9)


def test_a_cubic_wall_is_the_quadratic_one_on_a_parabolic_profile() -> None:
    """The populations of a parabolic flow are quadratic in the distance to the wall but
    for the ``u^2`` of the equilibrium, so a polynomial of degree 3 through them is the
    one of degree 2."""
    quadratic = poiseuille_error(degree=2, q=0.75, tau=TAU, fluid=12)[0]
    cubic = poiseuille_error(degree=3, q=0.75, tau=TAU, fluid=12)[0]

    assert cubic == pytest.approx(quadratic, rel=1e-3)
