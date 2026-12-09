# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/base/freestream.py`: closing a freestream state from what it
holds fixed."""

from __future__ import annotations

import pytest
from neurde.config.physics.compressible_fluids import (
    CompressibleFluidsParameters,
    CompressibleReferenceSpec,
)
from neurde.physics_schemes.base.freestream import (
    apply_freestream_closure,
    freestream_speed,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.fields import initial_fields
from tests.support.solvers import build_solver, solver_for

MACH_C_S = 0.1 / 3**0.5
"""The lattice speed of Mach 0.1: ``Ma sqrt(theta_0)``, ``theta_0 = 1/3``."""


def test_holding_the_viscosity_updates_the_reynolds_number() -> None:
    authored = CompressibleFluidsParameters(
        mach=0.5,
        kinematic_viscosity=0.02,
        specific_heat_ratio=1.4,
        prandtl=0.71,
        freestream_hold="viscosity",
        reference=CompressibleReferenceSpec(temperature=1.0, length=10.0),
    )

    closed = apply_freestream_closure(authored)

    sound_speed = (1.4 * 1.0) ** 0.5
    velocity = 0.5 * sound_speed
    assert abs(float(closed.reference.velocity) - velocity) < 1e-12
    assert abs(float(closed.reynolds) - (velocity * 10.0 / 0.02)) < 1e-12
    assert abs(float(closed.kinematic_viscosity) - 0.02) < 1e-12


def test_holding_the_reynolds_number_gives_the_dynamic_viscosity_through_the_density() -> (
    None
):
    """``nu = u L / Re`` and ``mu = rho_ref nu``, so a denser reference is a stiffer
    fluid."""
    mu = {}
    for density in (1.0, 2.5):
        authored = CompressibleFluidsParameters(
            mach=0.5,
            reynolds=100.0,
            specific_heat_ratio=1.4,
            prandtl=0.71,
            freestream_hold="reynolds",
            reference=CompressibleReferenceSpec(
                temperature=1.0, length=10.0, density=density
            ),
        )
        closed = apply_freestream_closure(authored)
        assert closed.kinematic_viscosity is not None
        mu[density] = closed.dynamic_viscosity, closed.kinematic_viscosity

    assert mu[1.0][0] == mu[1.0][1]
    assert mu[2.5][1] == mu[1.0][1]
    assert abs(mu[2.5][0] - 2.5 * mu[2.5][1]) < 1e-15


@pytest.mark.parametrize("variant", ["lattice", "SI", "SI_scaled"])
def test_the_freestream_speed_of_an_isothermal_physics_is_a_speed_in_the_case_units(
    variant: str,
) -> None:
    """Mach 0.1 is a lattice speed of 0.1 c_s; in a case whose velocity unit is C_u that
    is ``0.1 c_s C_u`` of its own units."""
    solver = solver_for("testing/minimal_weakly", variant=variant)

    speed = freestream_speed(kinetic_solver_of(solver).physics)

    assert speed == pytest.approx(
        MACH_C_S * solver.context.units.conversion.C_u, rel=1e-12
    )


def test_a_vortex_seeded_in_physical_units_starts_at_the_lattice_speed_of_its_mach() -> (
    None
):
    """The derived-grid case has a velocity unit of 17.3 m/s and seeds 1 m/s; the state
    the solver takes is ``Ma c_s`` cells per step."""
    run_cfg = compose_case("testing/minimal_weakly_optimal")
    solver, _ = build_solver(run_cfg)

    painted = initial_fields(run_cfg, solver).observables["velocity"]

    assert solver.context.units.conversion.C_u != pytest.approx(1.0)
    assert float(painted.abs().max()) == pytest.approx(MACH_C_S, rel=1e-3)


@pytest.mark.parametrize("variant", ["lattice", "SI", "SI_scaled"])
def test_a_case_seeds_the_same_lattice_state_in_every_unit_system(variant: str) -> None:
    """The case's own initializer in the case's units, then the solver's: the speed is
    ``Ma c_s`` and the temperature ``theta_0`` cells per step, whatever the velocity and
    temperature units."""
    run_cfg = compose_case("testing/minimal_weakly", UNIT_VARIANTS[variant])
    solver, _ = build_solver(run_cfg)

    seeded = initial_fields(run_cfg, solver).observables

    assert float(seeded["velocity"].abs().max()) == pytest.approx(MACH_C_S, rel=1e-2)
    assert float(seeded["temperature"].mean()) == pytest.approx(1.0 / 3.0, rel=1e-12)
