# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytic non-equilibrium seed of the cases whose initializer registers a corrector.

The seed is ``F = Feq + f_neq``. The correction must carry no mass and no momentum, and
its second moment must be the Chapman-Enskog stress

    sum_i f_neq_i e_ia e_ib = -2 rho nu S_ab,

with ``nu = Ma c_s N_x / Re``: the case's Reynolds number against N_x, the number of
cells along the first axis, and U = Ma c_s. For the Skordos / Latt-Chopard form
``f_neq_i = -(w_i rho nu / c_s^4) (e_ia e_ib - c_s^2 delta_ab) S_ab`` ([@Krueger2017, Eq. 5.86]) this follows from the fourth-order isotropy of D2Q9 and D3Q27,
``sum_i w_i e_ia e_ib e_ic e_id = c_s^4 (d_ab d_cd + d_ac d_bd + d_ad d_bc)``, and
``sum_i w_i e_ia e_ib = c_s^2 d_ab``. The strain rate is computed independently of the
initializers and of neurde, by ``tests.support.spectral.strain_by_numpy_fft``.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.parameters import (
    WeaklyCompressibleFluidsPhysicsParameters,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.solvers import build_solver
from tests.support.spectral import strain_by_numpy_fft


@pytest.mark.parametrize(
    ("case", "grid"),
    [
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1", [16, 16]),
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d", [8, 8, 8]),
        ("taylor_green_vortex/Re-50k_Ma-1en1", [16, 16]),
        ("taylor_green_vortex/Re-1600_Ma-1en1_3d", [8, 8, 8]),
    ],
)
def test_the_analytic_seed_adds_the_chapman_enskog_stress_and_no_mass_or_momentum(
    case: str, grid: list[int]
) -> None:
    run_cfg = compose_case(
        case,
        [
            f"case.discretization.spatial.grid={grid}",
            "case.discretization.temporal.grid=10",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    trial = kinetic_solver_of(solver)
    initial = run_initialize(trial, run_cfg, discretization)
    fields = trial.seed_populations_from_observables(
        initial.fields, population_corrector=initial.population_corrector
    )
    population = trial.physics.populations.populations[0]
    # The weakly compressible physics adds no seed shift, so F - Feq is the correction.
    f_neq = (fields.dists[population.label] - fields.dists[population.equilibrium])[0]
    density = fields.observables["density"][0, 0]
    velocity = fields.observables["velocity"][0]

    parameters = trial.context.physics_parameters_as(
        WeaklyCompressibleFluidsPhysicsParameters, reader="the analytic seed test"
    )
    sound_speed = math.sqrt(trial.lattice.reference_temperature)
    viscosity = parameters.mach * sound_speed * grid[0] / parameters.reynolds
    strain = torch.from_numpy(strain_by_numpy_fft(velocity.numpy())).to(f_neq)
    stress = -2.0 * density * viscosity * strain

    links = trial.lattice.velocities.to(f_neq)
    axes = "xyz"[: len(grid)]
    first_moment = torch.einsum(f"qa,q{axes}->a{axes}", links, f_neq)
    second_moment = torch.einsum(f"qa,qb,q{axes}->ab{axes}", links, links, f_neq)

    scale = stress.abs().max()
    assert scale > 0.0
    assert f_neq.sum(dim=0).abs().max() <= 1e-9 * scale
    assert first_moment.abs().max() <= 1e-9 * scale
    assert (second_moment - stress).abs().max() <= 1e-9 * scale


@pytest.mark.parametrize(
    ("case", "grid", "analytic"),
    [
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1", [16, 16], True),
        (
            "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d",
            [8, 8, 8],
            False,
        ),
        (
            "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_random_modes_forced_3d",
            [8, 8, 8],
            False,
        ),
    ],
)
def test_a_case_gets_an_analytic_seed_only_when_its_initializer_registers_a_corrector(
    case: str, grid: list[int], analytic: bool
) -> None:
    """The forced turbulence cases share the painted state of the decaying case but not
    its Chapman-Enskog correction, so they start from the consistent initialization."""
    run_cfg = compose_case(case, [f"case.discretization.spatial.grid={grid}"])
    solver, discretization = build_solver(run_cfg)

    initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)

    assert (initial.population_corrector is not None) is analytic
