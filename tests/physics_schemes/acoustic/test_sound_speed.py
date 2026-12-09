# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic sound speed is the lattice's, not an authored number.

The populations propagate at ``c_s = sqrt(theta0)`` cells per step whatever a case says,
so a stated ``c0`` could only agree with the grid or be wrong. It is derived instead: the
runtime parameters hold ``sqrt(theta0)`` in the solver's units, as the isothermal
physics do, and in physical units it is that times ``dx / dt``.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.simulation.access import kinetic_solver_of
from tests.support.acoustic_standing_wave import THETA_0
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import acoustic_parameters, case_context
from tests.support.physics import finalize_observables, lattice, physics_for
from tests.support.solvers import solver_for

"""The D2Q9 lattice reference temperature, written out rather than read from the lattice."""

DX, DT = 0.01, 0.002
SPEED_RATIO = DX / DT
"""``SI_scaled``: one unit of lattice velocity is 5 physical."""

PARAMETERS = {"kinematic_viscosity": 0.1 / 3.0, "reference": {"density": 1.2}}


@pytest.mark.parametrize("variant", ["lattice", "SI_scaled"])
def test_the_sound_speed_is_the_lattices_in_every_unit_system(variant: str) -> None:
    """In the case's units it is ``sqrt(theta_0)`` times the velocity unit; in the
    solver's it is ``sqrt(theta_0)``, whichever unit system the case is written in."""
    context = case_context(compose_case("acoustic/mvp", UNIT_VARIANTS[variant]))
    parameters = acoustic_parameters(context)
    velocity_unit = context.units.conversion.C_u

    assert float(parameters.fluid_sound_speed) == pytest.approx(
        math.sqrt(THETA_0) * velocity_unit, rel=1e-14
    )
    assert float(parameters.temperature) == pytest.approx(
        THETA_0 * velocity_unit**2, rel=1e-14
    )
    moved = parameters.converted(context.units)
    assert float(moved.fluid_sound_speed) == pytest.approx(
        math.sqrt(THETA_0), rel=1e-14
    )
    assert float(moved.temperature) == pytest.approx(THETA_0, rel=1e-14)


def test_the_physical_sound_speed_is_the_lattice_speed_times_dx_over_dt() -> None:
    solver = solver_for("acoustic/mvp", variant="SI_scaled")
    parameters = kinetic_solver_of(solver).physics.context.physics_parameters.case

    assert parameters.default_convection_velocity(
        lattice_temperature=1.0
    ) == pytest.approx(math.sqrt(THETA_0) * SPEED_RATIO, rel=1e-14)


def test_a_layer_at_the_grids_physical_sound_speed_is_the_lattice_speed() -> None:
    """A layer of ``c_s dx / dt`` m/s is the one a unit link crosses in a step: n =
    1."""
    speed = math.sqrt(THETA_0) * SPEED_RATIO
    medium = (
        "++case.physics.parameters.medium={axis: 1, interfaces: [], layers: "
        f"[{{fluid_sound_speed: {speed!r}}}]}}"
    )
    context = case_context(
        compose_case("acoustic/mvp", (*UNIT_VARIANTS["SI_scaled"], medium))
    )
    parameters = acoustic_parameters(context)
    lattice_parameters = parameters.converted(context.units)

    layer = lattice_parameters.layer_fluid_sound_speed
    assert layer is not None
    torch.testing.assert_close(
        layer / lattice_parameters.fluid_sound_speed,
        torch.ones(1, dtype=torch.float64),
        rtol=1e-12,
        atol=0,
    )


def test_the_recorded_pressure_is_the_lattice_sound_speed_squared_times_the_excess() -> (
    None
):
    """``p' = theta0 (rho - rho0)``, against the number written out, not the property."""
    physics = physics_for(Acoustic, PARAMETERS, velocity_set=lattice("D2Q9"))
    populations = torch.zeros(1, 9, 4, 4, dtype=torch.float64)
    populations[:, 0] = 1.2 + 0.03

    pressure = finalize_observables(physics, {"F": populations})["pressure"]

    torch.testing.assert_close(
        pressure, torch.full_like(pressure, THETA_0 * 0.03), rtol=1e-12, atol=0
    )
