# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The product form of the energy population ([@Saadat2021, Eqs. 36-38]): ``extended`` on
an energy population has ``G_lmn = 2 rho O_x^l O_y^m O_z^n E`` for every moment of the
nodes (``l, m, n <= 2``), ``O_a A = R T dA / du_a + u_a A``, ``E = C_v T + |u|^2 / 2``,
the moments in the lab velocity.

Those include the energy, its flux and the flux of the energy flux
``R = (H + u^2 / 2) P + p u u``, which sets the thermal conductivity. The oracle is the
operator itself, applied by automatic differentiation to the energy of a state, which
shares nothing with the construction.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from tests.support.solvers import (
    compressible_physics,
    fresh_solver_for,
    solver_units,
)

GRID = 4
SHIFT = "[0.3,0.1]"


def formal_moments(
    density: float, velocity: tuple[float, ...], temperature: float, gamma: float
) -> dict[tuple[int, ...], float]:
    """``2 rho O^l E`` for every ``l`` in ``{0, 1, 2}^D``, by applying the operator
    ``O_a A = R T dA / du_a + u_a A`` (R = 1) to ``E`` with autograd."""
    c_v = 1.0 / (gamma - 1.0)
    u = torch.tensor(velocity, dtype=torch.float64, requires_grad=True)
    energy = c_v * temperature + 0.5 * (u**2).sum()

    def apply(axis: int, expression: torch.Tensor) -> torch.Tensor:
        (gradient,) = torch.autograd.grad(expression, u, create_graph=True)
        return temperature * gradient[axis] + u[axis] * expression

    moments: dict[tuple[int, ...], float] = {}
    for powers in itertools.product(range(3), repeat=len(velocity)):
        expression = energy
        for axis, power in enumerate(powers):
            for _ in range(power):
                expression = apply(axis, expression)
        moments[powers] = 2.0 * density * float(expression)
    return moments


def test_the_product_form_has_the_moments_of_the_energy_operator() -> None:
    solver = fresh_solver_for(
        "testing/minimal_compressible",
        f"++case.discretization.spatial.grid=[{GRID},{GRID}]",
        "++case.discretization.temporal.grid=2",
        f"++case.lattice.shifts={SHIFT}",
        "++case.equilibrium_closure.G=extended",
    )
    physics = compressible_physics(solver)
    solver = kinetic_solver_of(solver)
    state = {"density": 1.3, "u_x": 0.04, "u_y": -0.03, "temperature": 0.3}
    ones = torch.ones(1, 1, GRID, GRID, dtype=torch.float64)
    observables = {
        "density": state["density"] * ones,
        "velocity": torch.stack(
            [state["u_x"] * ones[:, 0], state["u_y"] * ones[:, 0]], dim=1
        ),
        "temperature": state["temperature"] * ones,
    }
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=observables, units="lattice")
        solver.equilibria["G"](fields)
        population = fields.dists["Geq"][0, :, 0, 0]
    links = physics.lattice.velocities.double()
    expected = formal_moments(
        state["density"],
        (state["u_x"], state["u_y"]),
        state["temperature"],
        float(physics.physics_parameters.specific_heat_ratio),
    )

    for powers, value in expected.items():
        weights = torch.ones_like(population)
        for axis, power in enumerate(powers):
            weights = weights * links[:, axis] ** power
        assert float((weights * population).sum()) == pytest.approx(
            value, rel=1e-12, abs=1e-12
        ), powers
