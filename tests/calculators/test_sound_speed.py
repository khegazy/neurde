# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.calculators.macroscopic`: the Mach number is ``|u| / sqrt(gamma p / rho)`` of
the gas the physics describes, on any physics that has a specific heat ratio, and a case
that asks for it of one that has none is refused when it is built."""

from __future__ import annotations

import pytest
import torch
from neurde.calculators.macroscopic import Mach, MhdRegime
from neurde.config.components.calculators import MachConfig, MhdRegimeConfig
from neurde.fields import Fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for, solver_for

N = 6
F64 = torch.float64


def constant(value: float, channels: int = 1) -> torch.Tensor:
    return torch.full((1, channels, N, N), value, dtype=F64)


def state(density: float, speed: float, pressure: float) -> Fields:
    velocity = torch.cat([constant(speed), constant(0.0)], dim=1)
    return Fields.build(
        catalog=None,
        observables={
            "density": constant(density),
            "velocity": velocity,
            "pressure": constant(pressure),
            "temperature": constant(pressure / density),
        },
    )


@pytest.mark.parametrize(
    ("case", "gamma"),
    [
        ("testing/minimal_compressible", 1.4),
        ("testing/finite_volume_2d_uniform", 1.4),
        ("testing/minimal_compressible_mhd", 5.0 / 3.0),
    ],
)
def test_the_mach_number_of_a_gas_is_its_speed_over_its_sound_speed(
    case: str, gamma: float
) -> None:
    """``c_s^2 = gamma p / rho``: on a gas whose temperature is ``p / rho`` (the gas
    constant is 1 in the solver's units) it is ``gamma T``."""
    solver = solver_for(case)
    fields = state(density=1.2, speed=0.3, pressure=0.6)

    mach = Mach(MachConfig()).compute(fields, solver)["mach"]

    expected = 0.3 / (gamma * 0.6 / 1.2) ** 0.5
    torch.testing.assert_close(mach, torch.full_like(mach, expected))


def test_the_mach_number_of_compressible_mhd_is_its_sonic_mach_number() -> None:
    """The regime numbers' sonic Mach number and ``mach`` are the one quantity."""
    solver = solver_for("testing/minimal_compressible_mhd")
    fields = state(density=1.2, speed=0.3, pressure=0.6)
    fields.observables["magnetic_field"] = constant(0.1, channels=2)

    regime = MhdRegime(MhdRegimeConfig()).compute(fields, solver)["sonic_mach"]
    mach = Mach(MachConfig()).compute(fields, solver)["mach"]

    torch.testing.assert_close(mach, regime)


def test_the_finite_volume_mhd_solver_takes_the_gas_sound_speed_not_its_nodes() -> None:
    """The finite-volume solver records the variance of its nodes as ``temperature``,
    which is no gas temperature; the sound speed is the gas's own."""
    solver = finite_volume_solver(
        solver_for("testing/minimal_compressible_mhd_finite_volume")
    )
    fields = state(density=1.2, speed=0.3, pressure=0.6)
    fields.observables["temperature"] = constant(40.0)

    mach = Mach(MachConfig()).compute(fields, solver)["mach"]

    expected = 0.3 / (5.0 / 3.0 * 0.6 / 1.2) ** 0.5
    torch.testing.assert_close(mach, torch.full_like(mach, expected))


@pytest.mark.parametrize(
    "case",
    [
        "testing/minimal_weakly",
        "testing/minimal_swe",
        "testing/finite_volume_weakly_compressible_2d",
    ],
)
@pytest.mark.parametrize("output", ["mach", "mhd_regime"])
def test_a_physics_with_no_specific_heat_ratio_is_refused_when_built(
    case: str, output: str
) -> None:
    with pytest.raises(ValueError, match=rf"the '{output}' output needs a gas"):
        fresh_solver_for(case, f"++case.physics.output_variables=[{output}]")
