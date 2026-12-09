# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A Riemann problem whose interface cuts the mesh (`neurde/initialization/riemann.py`):

the cells the plane crosses hold the share of each state it leaves in them.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.riemann import left_fraction
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.solvers import fresh_solver_for

TAU = torch.float64
GRID = "case.discretization.spatial.grid=[24,24]"


def fraction(
    distance: float, widths: tuple[float, ...], normal: tuple[float, ...]
) -> float:
    return float(left_fraction(torch.tensor([distance], dtype=TAU), widths, normal))


@pytest.mark.parametrize("distance", [-0.3, -0.1, 0.0, 0.2, 0.45])
def test_a_plane_across_one_axis_leaves_the_share_of_the_cell_behind_it(
    distance: float,
) -> None:
    width = 0.5

    left = fraction(distance, (width, 0.5), (1.0, 0.0))

    # The cell spans distance +- width / 2; the negative side is the part below zero.
    assert left == pytest.approx(min(max(0.5 - distance / width, 0.0), 1.0), abs=1e-14)


def test_a_diagonal_plane_through_the_centre_halves_the_cell_and_cuts_a_corner_by_its_area() -> (
    None
):
    root_half = math.sqrt(0.5)
    diagonal = (root_half, root_half)

    assert fraction(0.0, (1.0, 1.0), diagonal) == pytest.approx(0.5, abs=1e-14)
    # A plane that leaves 0.3 / sqrt(1/2) = 0.4243 of each side between it and the
    # corner at the far end of the cell's diagonal: a right triangle of area 0.4243**2 / 2.
    reach = 0.3
    corner = fraction(root_half - reach, (1.0, 1.0), diagonal)
    assert corner == pytest.approx(0.5 * (reach / root_half) ** 2, abs=1e-14)


@pytest.mark.parametrize(
    "normal",
    [(0.8660254037844386, 0.5), (0.6, 0.0, 0.8), (1 / math.sqrt(3),) * 3],
    ids=("30-degrees", "two-axes-of-three", "obstacle-diagonal"),
)
def test_the_two_sides_of_a_plane_share_each_cell_between_them(
    normal: tuple[float, ...],
) -> None:
    distance = torch.linspace(-0.3, 0.3, 61, dtype=TAU)
    widths = (0.1, 0.2, 0.1)[: len(normal)]

    here = left_fraction(distance, widths, normal)
    there = left_fraction(-distance, widths, normal)

    assert torch.allclose(here + there, torch.ones_like(here), atol=1e-13)
    assert bool((here.diff() <= 1e-13).all()), "the share falls as the cell moves up"
    assert float(here[0]) == 1.0 and float(here[-1]) == 0.0


def test_a_cell_a_plane_runs_parallel_to_is_not_made_noisy_by_the_axis_it_does_not_cross() -> (
    None
):
    """A normal with a component of 1e-9 is a plane across one axis, not a sum that
    cancels to a ragged fraction."""
    distance = torch.linspace(-0.04, 0.04, 9, dtype=TAU)

    tilted = left_fraction(distance, (0.1, 0.1), (1.0, 1e-9))
    straight = left_fraction(distance, (0.1, 0.1), (1.0, 0.0))

    assert torch.allclose(tilted, straight, atol=1e-8)


def painted(case: str, *overrides: str):
    run_cfg = compose_case(case, list(overrides))
    solver = fresh_solver_for(case, *overrides)
    return run_cfg, solver, initial_fields(run_cfg, solver, equilibrium=True)


def test_a_plane_through_the_centre_of_the_box_leaves_half_of_it_to_each_state() -> (
    None
):
    """Whatever the angle, the plane through the centre splits a square into halves, so
    the box holds half the mass and energy of each state."""
    run_cfg, solver, fields = painted("oblique_riemann/default", GRID)
    cell = (1.0 / 24) ** 2

    density = fields.observables["density"]
    mass = float(density.sum()) * cell

    assert mass == pytest.approx(0.5 * (1.0 + 0.125), rel=1e-13)
    assert float(density.max()) == 1.0 and float(density.min()) == 0.125
    # Cells the plane crosses hold a mix, strictly between the states.
    assert int(((density > 0.125 + 1e-6) & (density < 1.0 - 1e-6)).sum()) >= 24
    pressure = fields.observables["density"] * fields.observables["temperature"]
    gamma = 1.4
    energy = float((pressure / (gamma - 1.0)).sum()) * cell
    assert energy == pytest.approx(0.5 * (0.15 + 0.015) / (gamma - 1.0), rel=1e-13)


def test_a_boosted_problem_holds_the_momentum_of_its_boost() -> None:
    run_cfg, solver, fields = painted(
        "oblique_riemann/boosted", "case.discretization.spatial.grid=[24,24]"
    )
    cell = (2.0 / 24) ** 2

    density = fields.observables["density"]
    momentum = (density * fields.observables["velocity"]).sum(dim=(0, 2, 3))[:2] * cell

    # Mass 2^2 * (1 + 0.125) / 2, the states at rest in the frame of the boost.
    assert momentum.tolist() == pytest.approx([0.6 * 2.25, -0.4 * 2.25], rel=1e-13)


def test_a_three_dimensional_plane_is_painted_the_same_way() -> None:
    run_cfg, solver, fields = painted(
        "oblique_riemann/diagonal_3d", "case.discretization.spatial.grid=[12,12,12]"
    )

    density = fields.observables["density"]

    assert float(density.sum()) / 12**3 == pytest.approx(0.5 * (1.0 + 0.125), rel=1e-13)
    assert torch.allclose(density, density.permute(0, 1, 3, 4, 2), rtol=1e-12), (
        "symmetric in x, y, z"
    )
