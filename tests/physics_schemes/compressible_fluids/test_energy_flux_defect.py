# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/compressible_fluids`: the flux of the energy flux an energy
equilibrium lacks, and the population that restores it [@Saadat2021, Eq. 38; @Tran2022,
Eqs. 9, 12].

The conductivity of the two-population model is set by the heat flux ``G`` relaxes, and
that by the divergence of ``R_ab = sum c_a c_b G_eq``. The gas's is ``(H + u^2 / 2) P + p u
u``. The maximum-entropy equilibrium that fixes the energy and its flux (the default
closure) leaves ``R`` at ``2 p C_v T`` at rest where the gas has ``2 p C_p T``, a
conductivity ``1 / gamma`` of the physical one, so the physics extends the equilibrium by
the difference as it extends ``F`` by the anomaly of the lattice. What that does to the
transport is in ``test_collisions.py`` (the entropy mode, at rest and in a moving gas).
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.solver import LBMSolver
from tests.support.contexts import halo_domain
from tests.support.externals import single_rank_process_group
from tests.support.solvers import (
    compressible_physics,
    fresh_solver_for,
    solver_units,
)

GRID = 8


def compressible_solver(
    *overrides: str, grid: tuple[int, int] = (GRID, GRID), domain=None
) -> BaseSolver:
    return fresh_solver_for(
        "testing/minimal_compressible",
        f"++case.discretization.spatial.grid={list(grid)}",
        "++case.discretization.temporal.grid=2",
        *overrides,
        domain=domain,
    )


def uniform_observables(
    density: float, velocity: tuple[float, float], temperature: float
) -> dict[str, torch.Tensor]:
    ones = torch.ones(1, 1, GRID, GRID, dtype=torch.float64)
    return {
        "density": density * ones,
        "velocity": torch.stack([v * ones[:, 0] for v in velocity], dim=1),
        "temperature": temperature * ones,
    }


def random_observables(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (1, 1, GRID, GRID)
    return {
        "density": 1.0 + 0.3 * torch.rand(shape, generator=generator).double(),
        "velocity": 0.1 * torch.randn(1, 2, GRID, GRID, generator=generator).double(),
        "temperature": 0.2 + 0.1 * torch.rand(shape, generator=generator).double(),
    }


def carrier(solver: BaseSolver, observables: dict[str, torch.Tensor]) -> Fields:
    """The carrier of *observables* with the equilibria of the run and what the physics
    keeps with them."""
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    fields = solver.make_fields(observables=observables, units="lattice")
    return solver.compute_equilibrium_populations(fields)


def test_the_maximum_entropy_energy_equilibrium_lacks_two_rho_thermal_squared_at_rest() -> (
    None
):
    """``R_xx = 2 p C_v T`` where the gas has ``2 p C_p T``: the defect is ``2 rho
    (RT)^2`` on the diagonal and nothing off it."""
    solver = compressible_solver("++case.lattice.shifts=[0.0,0.0]")
    physics = compressible_physics(solver)
    density, temperature = 1.3, 0.25
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, uniform_observables(density, (0.0, 0.0), temperature))
        defect = physics.corrections.energy_flux_defect(fields)[0, :, :, 0, 0]

    expected = 2.0 * density * temperature**2 * torch.eye(2, dtype=torch.float64)
    torch.testing.assert_close(defect, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("shifts", ["[0.0,0.0]", "[0.3,0.1]"])
def test_the_product_form_energy_equilibrium_has_no_defect(shifts: str) -> None:
    """It carries the gas's flux of the energy flux in the lab frame, a shifted lattice
    included, at a random state."""
    solver = compressible_solver(
        f"++case.lattice.shifts={shifts}",
        "++case.equilibrium_closure.G=extended",
    )
    physics = compressible_physics(solver)
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, random_observables(1))
        defect = physics.corrections.energy_flux_defect(fields)
        scale = float(fields.dists["Geq"].abs().max())

    assert float(defect.abs().max()) < 1e-12 * scale


def test_the_compensation_is_a_population_of_flux_and_no_mass() -> None:
    """
    ``W c .

    x / T``: no energy, the flux ``-(1 - 1 / (2 thermal_time_scale)) d_a defect_ab`` on
    the unshifted links, and no second moment beyond the one that flux implies.
    """
    solver = compressible_solver("++case.lattice.shifts=[0.3,0.1]")
    physics = compressible_physics(solver)
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, random_observables(2))
        fields.mesoscopic["thermal_time_scale"] = torch.full(
            (1, 1, GRID, GRID), 0.9, dtype=torch.float64
        )
        divergence = fields.mesoscopic["energy_flux_defect_divergence"]
        population = physics.corrections.energy_flux_compensation(fields)
    links = physics.lattice.grad_abscissae.double()

    torch.testing.assert_close(
        population.sum(1, keepdim=True),
        torch.zeros(1, 1, GRID, GRID, dtype=torch.float64),
        rtol=0,
        atol=1e-14,
    )
    torch.testing.assert_close(
        torch.einsum("bq...,qa->ba...", population, links),
        -(1.0 - 0.5 / 0.9) * divergence,
        rtol=1e-12,
        atol=1e-14,
    )
    assert float(divergence.abs().max()) > 1e-3, "no defect to see"


def test_the_divergence_is_the_central_difference_of_the_defect() -> None:
    """``d_a defect_ab`` summed over ``a``, periodic box, no obstacle."""
    solver = compressible_solver("++case.lattice.shifts=[0.0,0.0]")
    physics = compressible_physics(solver)
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, random_observables(3))
        defect = physics.corrections.energy_flux_defect(fields)
        divergence = fields.mesoscopic["energy_flux_defect_divergence"]

    expected = sum(
        0.5
        * (
            torch.roll(defect[:, axis], -1, dims=2 + axis)
            - torch.roll(defect[:, axis], 1, dims=2 + axis)
        )
        for axis in range(2)
    )
    torch.testing.assert_close(divergence, expected, rtol=1e-12, atol=1e-14)


def test_the_divergence_of_a_checkerboard_is_zero() -> None:
    """The central difference does not see the grid-scale mode, so the compensation
    never drives it (the mode an equilibrium that carries ``R`` can be unstable to)."""
    solver = compressible_solver("++case.lattice.shifts=[0.0,0.0]")
    physics = compressible_physics(solver)
    x = torch.arange(GRID).view(GRID, 1)
    y = torch.arange(GRID).view(1, GRID)
    checkerboard = ((-1.0) ** (x + y)).double()
    observables = uniform_observables(1.0, (0.0, 0.0), 0.25)
    observables["temperature"] = observables["temperature"] + 0.01 * checkerboard
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, observables)
        defect = physics.corrections.energy_flux_defect(fields)
        divergence = fields.mesoscopic["energy_flux_defect_divergence"]

    assert float((defect - defect.mean(dim=(-2, -1), keepdim=True)).abs().max()) > 1e-4
    assert float(divergence.abs().max()) < 1e-12


def test_a_rank_reads_the_halo_of_the_cells_next_to_it_as_the_grid_does() -> None:
    """One rank that owns the whole periodic box and carries a halo on ``x`` is the
    decomposed path with a real exchange and no peer."""
    observables = random_observables(4)
    whole = compressible_solver()
    with torch.no_grad(), solver_units(whole):
        expected = compressible_physics(
            whole
        ).corrections.energy_flux_defect_divergence(carrier(whole, observables))

    domain = halo_domain((GRID, GRID), halo_width=(1, 0), periodic=True)
    with single_rank_process_group():
        decomposed = compressible_solver(domain=domain)
        with torch.no_grad(), solver_units(decomposed):
            got = compressible_physics(
                decomposed
            ).corrections.energy_flux_defect_divergence(
                carrier(decomposed, observables)
            )

    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-14)
