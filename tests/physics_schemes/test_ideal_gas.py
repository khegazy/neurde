# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ideal-gas equation of state of the compressible and MHD physics: ``p = R rho T``
inverted for the density. The weakly compressible isothermal physics records the pressure
fluctuation about a reference, not `R rho T`, so it inverts its own law
(`tests/physics_schemes/weakly_compressible_isothermal_fluids`).
"""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.simulation.access import kinetic_solver_of
from tests.support.solvers import solver_for

IDEAL_GAS_CASES = [
    "testing/minimal_compressible",
    "testing/minimal_mhd",
]


@pytest.mark.parametrize("case", IDEAL_GAS_CASES)
def test_get_density_inverts_p_equals_rho_r_t(case: str) -> None:
    physics = kinetic_solver_of(solver_for(case)).physics
    assert isinstance(physics, StatedByPressure)
    gas_constant = physics.physics_parameters.R_specific
    density = torch.tensor(1.3, dtype=torch.float64)
    temperature = torch.tensor(0.25, dtype=torch.float64)

    pressure = gas_constant * density * temperature

    torch.testing.assert_close(physics.get_density(pressure, temperature), density)
    torch.testing.assert_close(
        physics.get_temperature_from_pressure(pressure, density), temperature
    )


@pytest.mark.parametrize("case", IDEAL_GAS_CASES)
def test_a_cold_gas_keeps_its_density(case: str) -> None:
    """The divisor ``R T`` is a state variable, guarded by the floor: a temperature of
    1e-20 is not lifted to roundoff, which would give a density 1e7 too small."""
    physics = kinetic_solver_of(solver_for(case)).physics
    assert isinstance(physics, StatedByPressure)
    gas_constant = physics.physics_parameters.R_specific
    temperature = torch.tensor(1e-20, dtype=torch.float64)
    pressure = torch.tensor(1e-24, dtype=torch.float64)

    torch.testing.assert_close(
        physics.get_density(pressure, temperature),
        pressure / (gas_constant * temperature),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("case", ["testing/minimal", "testing/minimal_swe"])
def test_a_physics_with_no_pressure_law_refuses_the_relation(case: str) -> None:
    """Acoustic and shallow water have no pressure-to-density law of their own."""
    physics = kinetic_solver_of(solver_for(case)).physics
    assert physics is not None

    assert not isinstance(physics, StatedByPressure)
