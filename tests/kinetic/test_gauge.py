# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/kinetic/gauge.py`: which frame a cell's populations live in.

A fixed gauge is the lattice's own nodes in every cell, whatever the observables: the velocity of
the fluid is in its populations (``f_q = w_q rho (1 + c_q . u / theta)`` has momentum
``rho u``, and ``rho W`` none).
"""

from __future__ import annotations

import torch
from neurde.kinetic.gauge import FixedGauge
from neurde.kinetic.moments import first_moment
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.physics import lattice
from tests.support.solvers import solver_for

GRID = (5, 4)
DENSITY = 1.3
VELOCITY = (0.02, -0.03)


def _observables() -> tuple[torch.Tensor, torch.Tensor]:
    velocity = torch.tensor(VELOCITY, dtype=torch.float64).view(1, 2, 1, 1)
    temperature = torch.full((1, 1, *GRID), 0.4, dtype=torch.float64)
    return velocity.expand(1, 2, *GRID).clone(), temperature


def _first_order_population(d2q9, velocity: torch.Tensor) -> torch.Tensor:
    weights = d2q9.static_weights.view(1, -1, 1, 1)
    c = d2q9.velocities.view(1, -1, 2, 1, 1)
    along = (c * velocity.unsqueeze(1)).sum(dim=2)
    return DENSITY * weights * (1.0 + along / d2q9.reference_temperature)


def test_a_fixed_gauge_gives_every_cell_the_lattices_own_nodes() -> None:
    d2q9 = lattice("D2Q9")
    velocity, temperature = _observables()
    gauge = FixedGauge(d2q9.reference_temperature)

    nodes = gauge.nodes(d2q9, velocity, temperature)
    elsewhere = gauge.nodes(d2q9, 3.0 * velocity, 0.5 * temperature)

    assert nodes.shape == (1, 9, 2, *GRID)
    torch.testing.assert_close(nodes, elsewhere)
    torch.testing.assert_close(nodes[0, :, :, 2, 1], d2q9.velocities)


def test_the_nodes_of_a_fixed_gauge_have_the_variance_of_the_gauge() -> None:
    """The nodes are the lattice nodes scaled to the temperature of the gauge."""
    d2q9 = lattice("D2Q9")
    velocity, temperature = _observables()
    gauge = FixedGauge(2.0 * d2q9.reference_temperature)

    nodes = gauge.nodes(d2q9, velocity, temperature)

    torch.testing.assert_close(
        nodes[0, :, :, 2, 1], 2.0**0.5 * d2q9.velocities, rtol=1e-12, atol=0.0
    )
    torch.testing.assert_close(
        gauge.frame(velocity, temperature).temperature,
        gauge.variance(temperature),
    )


def test_a_fixed_gauge_is_at_rest_at_the_reference_temperature() -> None:
    velocity, temperature = _observables()

    frame = FixedGauge(0.25).frame(velocity, temperature)

    assert float(frame.velocity.abs().max()) == 0.0
    torch.testing.assert_close(frame.temperature, torch.full_like(temperature, 0.25))


def test_the_variance_of_the_nodes_is_the_lattices_whatever_the_temperature() -> None:
    """What a viscosity is taken over: ``theta`` of the lattice, whatever the
    temperature of the cell."""
    _, temperature = _observables()
    varying = temperature * torch.linspace(0.5, 2.0, GRID[0]).view(1, 1, GRID[0], 1)

    torch.testing.assert_close(
        FixedGauge(0.25).variance(varying), torch.full_like(varying, 0.25)
    )


def test_the_fluids_velocity_is_in_the_populations_of_a_fixed_gauge() -> None:
    """``rho W`` has no momentum on the lattice's nodes, and the first-order
    population has ``rho u``."""
    d2q9 = lattice("D2Q9")
    velocity, temperature = _observables()
    theta = torch.full_like(temperature, d2q9.reference_temperature)
    weights = d2q9.static_weights.view(1, -1, 1, 1)
    at_rest = DENSITY * weights.expand(1, 9, *GRID)
    moving = _first_order_population(d2q9, velocity)

    nodes = FixedGauge(d2q9.reference_temperature).nodes(d2q9, velocity, theta)

    assert float(first_moment(at_rest, nodes).abs().max()) < 1e-14
    torch.testing.assert_close(
        first_moment(moving, nodes), DENSITY * velocity, rtol=1e-12, atol=1e-14
    )


def test_a_finite_volume_run_of_the_compressible_physics_is_in_the_fixed_gauge() -> (
    None
):
    solver = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[16]")
    )

    velocity, temperature = _observables()
    frame = solver.kinetics.frame_of(velocity, temperature, floor=1e-3)

    assert float(frame.velocity.abs().max()) == 0.0
    torch.testing.assert_close(
        frame.temperature,
        torch.full_like(temperature, solver.lattice.reference_temperature),
    )
