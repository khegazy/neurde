# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The body force of the finite-volume step on a model with no energy population: the weakly
compressible isothermal fluid, one population on the lattice's own nodes.

The nodes relative to the fluid are ``c - u``, which the source must use or it adds
``rho u . G / R T`` of mass.
"""

from __future__ import annotations

import pytest
import torch
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

CASE = "testing/finite_volume_weakly_compressible_2d"
GRID = (
    "case.discretization.spatial.grid=[8,8]",
    "case.discretization.spatial.length=[8.0,8.0]",
)
CENTERINGS = (
    "explicit",
    "midpoint",
    "trapezoid",
    "trapezoid_corrector",
    "characteristic",
)


@pytest.mark.parametrize("centering", CENTERINGS)
def test_a_box_of_the_isothermal_fluid_under_a_constant_force_gains_the_force_and_no_mass(
    centering: str,
) -> None:
    """A periodic box at rest accelerates at the force and keeps its mass to roundoff,
    at every time centering (a relaxation time that is the physics' constant, not a
    field, included)."""
    acceleration = 0.002
    run_cfg = compose_case(
        CASE,
        (
            *GRID,
            f"+case.physics.forcing_term={{type: constant, force: [{acceleration}, 0.0], "
            f"force_centering: {centering}}}",
        ),
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    shape = (1, 1, 8, 8)
    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)  # stages the periodic boundary on the solver
        fields = solver.initialize_from_primitives(
            {
                "density": torch.ones(shape, dtype=torch.float64),
                "velocity": torch.zeros(1, 2, 8, 8, dtype=torch.float64),
                "temperature": torch.full(
                    shape, solver.lattice.reference_temperature, dtype=torch.float64
                ),
            }
        )
        out = solver(fields, pred_length=40, save_results=False)

    elapsed = float(out.observables["time"].flatten()[0])
    velocity = float(out.observables["velocity"][:, 0].mean())
    assert float(out.observables["density"].mean()) == pytest.approx(1.0, abs=1e-12)
    assert velocity == pytest.approx(acceleration * elapsed, rel=1e-3)


def test_an_energy_source_on_a_model_with_no_gas_energy_is_refused_at_build() -> None:
    """An isothermal bath absorbs a heat source: the build says so, naming the physics,
    its populations and the physics to use."""
    with pytest.raises(ValueError, match="carry no gas energy") as refusal:
        compose_case(
            CASE,
            (*GRID, "+case.physics.forcing_term={type: uniform_energy, rate: 0.01}"),
        )

    assert "WeaklyCompressibleIsothermalFluids" in str(refusal.value)
    assert "compressible_fluids" in str(refusal.value)
