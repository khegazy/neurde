# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric/extended.py`: the mass population's product form
[@Saadat2021, Eq. 20] on every lattice that is a three-point product.

The equilibrium is the product over the axes of one three-node factor whose moments are
``1``, ``v`` and ``v^2 + T``, so its moments are those of the Maxwellian up to the second
(``sum f = rho``, ``sum c f = rho v``, ``sum c_a c_b f = rho (v_a v_b + T delta_ab)``)
in any dimension. The energy population's form is in ``test_energy_flux_tensor.py``.
"""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from tests.support.solvers import fresh_solver_for, solver_units

TEMPERATURE = 0.3


@pytest.mark.parametrize(
    ("lattice", "grid"),
    [("d1q3", [6]), ("d2q9", [6, 5]), ("d3q27", [4, 4, 3])],
)
def test_the_mass_product_form_has_the_maxwellian_moments_up_to_the_second(
    lattice: str, grid: list[int]
) -> None:
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"lattice@case.lattice={lattice}",
        f"++case.discretization.spatial.grid={grid}",
        "++case.discretization.temporal.grid=2",
        "++case.equilibrium_closure.F=extended",
    )
    solver = kinetic_solver_of(solver)
    dim = len(grid)
    generator = torch.Generator().manual_seed(0)
    density = 1.0 + 0.3 * torch.rand(1, 1, *grid, generator=generator).double()
    velocity = 0.05 * torch.randn(1, dim, *grid, generator=generator).double()
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full((1, 1, *grid), TEMPERATURE).double(),
    }
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=observables, units="lattice")
        solver.equilibria["F"](fields)
        population = fields.dists["Feq"]
    nodes = solver.physics.lattice.grad_abscissae.double()

    torch.testing.assert_close(population.sum(1, keepdim=True), density)
    torch.testing.assert_close(
        torch.einsum("bq...,qa->ba...", population, nodes), density * velocity
    )
    second = torch.einsum("bq...,qa,qc->bac...", population, nodes, nodes)
    expected = torch.einsum("bx...,bz...->bxz...", density * velocity, velocity)
    for axis in range(dim):
        expected[:, axis, axis] += density[:, 0] * TEMPERATURE
    torch.testing.assert_close(second, expected)
