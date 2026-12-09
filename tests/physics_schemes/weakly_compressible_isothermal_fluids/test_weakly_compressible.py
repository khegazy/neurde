# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/weakly_compressible_isothermal_fluids`: the recorded pressure is
the rest-state fluctuation ``cs^2 (rho - 1)``.

``get_pressure`` is the fluctuation, and a pressure-authored initial condition
inverts it as ``rho_l = 1 + p_fl / cs^2``. The removed lattice background constant is
not recorded: it tracks the grid resolution, not the physics.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.solver.lbm.physics.weakly_compressible_isothermal_fluids import (
    LBMWeaklyCompressibleIsothermalFluids,
)
from tests.support import strategies as st_k
from tests.support.physics import finalize_observables, physics_for


@pytest.fixture(scope="module")
def physics() -> LBMWeaklyCompressibleIsothermalFluids:
    return physics_for(
        LBMWeaklyCompressibleIsothermalFluids, {"reynolds": 100.0, "mach": 0.1}
    )


def test_wc_pressure_is_rest_state_fluctuation(
    physics: LBMWeaklyCompressibleIsothermalFluids,
) -> None:
    """The pressure is ``cs^2 (rho - 1)``, and the undisturbed state records exactly
    zero rather than ``cs^2 * 1``."""
    cs2 = physics.physics_parameters.fluid_sound_speed**2
    rho = 1.0 + 1e-4 * torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)

    pressure = physics.get_pressure({"density": rho})
    rest = physics.get_pressure({"density": torch.ones(4, dtype=torch.float64)})

    torch.testing.assert_close(pressure, cs2 * (rho - 1.0))
    assert torch.equal(rest, torch.zeros(4, dtype=torch.float64))


@pytest.mark.property
@given(density=st_k.positive_tensor((16,), low=0.9, high=1.1))
@settings(max_examples=30)
def test_wc_get_density_inverts_the_recorded_pressure(
    physics: LBMWeaklyCompressibleIsothermalFluids, density: torch.Tensor
) -> None:
    """A boundary prescribes the pressure the physics records, the fluctuation, so
    ``get_density(get_pressure(rho)) = rho`` (``rho = rho_0 + p' / cs^2``), at
    any temperature: the fluid is isothermal."""
    pressure = physics.get_pressure({"density": density})

    for temperature in (0.25, 3.0):
        back = physics.get_density(
            pressure, torch.tensor(temperature, dtype=torch.float64)
        )
        torch.testing.assert_close(back, density, rtol=1e-14, atol=0.0)


def test_wc_the_reference_pressure_is_the_reference_density(
    physics: LBMWeaklyCompressibleIsothermalFluids,
) -> None:
    """
    The recorded pressure of the rest state is zero, so a boundary at the reference
    pressure is at the reference density.

    The absolute ideal gas ``p / (R T)`` gave
    zero density there: the fluctuation is not the pressure of that law.
    """
    rest = physics.get_density(
        torch.zeros((), dtype=torch.float64), torch.ones((), dtype=torch.float64)
    )

    torch.testing.assert_close(
        rest,
        torch.as_tensor(
            physics.physics_parameters.reference.density, dtype=torch.float64
        ),
    )


def test_wc_finalize_observables_pressure_is_fluctuation(
    physics: LBMWeaklyCompressibleIsothermalFluids,
) -> None:
    populations = torch.rand(2, 9, 8, 8, dtype=torch.float64) / 9.0 + 0.05

    observables = finalize_observables(physics, {"F": populations})

    density = populations.sum(dim=1, keepdim=True)
    cs2 = physics.physics_parameters.fluid_sound_speed**2
    torch.testing.assert_close(observables["pressure"], cs2 * (density - 1.0))


def test_wc_riemann_invariant_integrates_the_sound_speed_over_the_density(
    physics: LBMWeaklyCompressibleIsothermalFluids,
) -> None:
    """``dPhi/drho = c_s / rho`` (the definition: ``Phi = c_s ln rho`` for ``p = c_s^2
    rho``), the speed is ``c_s`` whatever the density, and the density is recovered."""
    sound_speed = physics.physics_parameters.fluid_sound_speed
    density = torch.tensor([0.8, 1.0, 1.3], dtype=torch.float64)
    step = 1e-6

    slope = (
        physics.get_riemann_invariant(density + step)
        - physics.get_riemann_invariant(density - step)
    ) / (2 * step)

    torch.testing.assert_close(slope, sound_speed / density)
    torch.testing.assert_close(
        physics.get_wave_speed(density), sound_speed * torch.ones_like(density)
    )
    torch.testing.assert_close(
        physics.get_mass_from_riemann_invariant(physics.get_riemann_invariant(density)),
        density,
    )
