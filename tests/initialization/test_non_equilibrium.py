# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`non_equilibrium_from_strain`: the Skordos / Latt-Chopard part of the populations.

For a symmetric strain rate ``S`` and a density ``rho``, the part ``f_neq`` has no mass and
no momentum, and its second moment is the Chapman-Enskog stress
``sum_i f_neq_i e_ia e_ib = -2 rho nu S_ab`` ([@Krueger2017, Eq. 5.86]). The identity
follows from the isotropy of the lattice to fourth order. The test states it on D2Q9 and
D3Q27 for a strain that is not the strain of any flow, so that the function is held to the
stress and not to a velocity field of an initializer.
"""

from __future__ import annotations

import pytest
import torch
from neurde.initialization.non_equilibrium import non_equilibrium_from_strain
from neurde.simulation.access import kinetic_solver_of
from tests.support.solvers import fresh_solver_for, solver_default_dtype, solver_units

CASES = [
    ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1", [8, 8]),
    ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d", [6, 6, 6]),
]


def random_state(dim: int, grid: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """A density that varies from cell to cell, and a symmetric strain that does too."""
    generator = torch.Generator().manual_seed(7)
    density = 1.0 + 0.2 * torch.rand(
        1, 1, *grid, generator=generator, dtype=torch.float64
    )
    raw = torch.randn(dim, dim, *grid, generator=generator, dtype=torch.float64)
    return density, 0.5 * (raw + raw.transpose(0, 1))


@pytest.mark.parametrize(("case", "grid"), CASES)
def test_the_part_has_no_mass_no_momentum_and_the_chapman_enskog_stress(
    case: str, grid: list[int]
) -> None:
    solver = fresh_solver_for(case, f"case.discretization.spatial.grid={grid}")
    trial = kinetic_solver_of(solver)
    density, strain = random_state(len(grid), grid)

    with solver_default_dtype(trial), solver_units(solver):
        part = non_equilibrium_from_strain(trial, density, strain)
        viscosity = trial.physics.require_kinematic_viscosity_lattice().item()

    assert part.shape == (1, trial.lattice.Q, *grid)
    links = trial.lattice.velocities.to(part)
    axes = "xyz"[: len(grid)]
    f_neq = part[0]
    first_moment = torch.einsum(f"qa,q{axes}->a{axes}", links, f_neq)
    second_moment = torch.einsum(f"qa,qb,q{axes}->ab{axes}", links, links, f_neq)
    stress = -2.0 * density[0, 0] * viscosity * strain

    scale = stress.abs().max()
    assert f_neq.sum(dim=0).abs().max() <= 1e-12 * scale
    assert first_moment.abs().max() <= 1e-12 * scale
    assert (second_moment - stress).abs().max() <= 1e-12 * scale


def test_the_part_has_the_dtype_of_the_strain() -> None:
    case, grid = CASES[0]
    solver = fresh_solver_for(case, f"case.discretization.spatial.grid={grid}")
    trial = kinetic_solver_of(solver)
    density, strain = random_state(len(grid), grid)

    with solver_default_dtype(trial), solver_units(solver):
        part = non_equilibrium_from_strain(
            trial, density.to(torch.float32), strain.to(torch.float32)
        )

    assert part.dtype == torch.float32
