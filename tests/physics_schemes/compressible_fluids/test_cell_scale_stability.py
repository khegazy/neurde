# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The cell-scale waves of the compressible LBM at low viscosity.

A periodic box of gas at rest, ``T = 1/3``, under BGK at ``nu = 0.0037``, with seeded white
noise of ``1e-9`` in density and temperature. The one-step operator of the energy and
flux closure [@Tran2022] has a band of propagating waves at ``k dx`` 2.1 to 2.9 whose
eigenvalue modulus is 1.21 (the 36 x 36 eigenproblem of ``F`` and ``G``;
``docs/notes/research/levermore_g_bulk_instability.md``), so the noise grows by 1e9 in 120
steps. The closures that fix the flux of the energy flux, or carry it (the product form),
have every eigenvalue of it on the unit circle below ``T_c = 1 - 1 / sqrt(1 + C_v / D)``
(1/3 at ``gamma = 1.4`` in 2-D), and the noise decays.

The Newton tolerance of the shipped closure (1e-6) is the floor of what the solve can
resolve, so the test tightens it: a perturbation of 1e-9 is below it.
"""

from __future__ import annotations

import pytest
import torch
from tests.support.solvers import fresh_solver_for, rollout_from_observables

N_X, N_Y, STEPS = 48, 8, 100
AMPLITUDE = 1e-9
VISCOSITY = 0.0037
TEMPERATURE = 1.0 / 3.0


def growth(closure: str, temperature: float = TEMPERATURE) -> float:
    """The largest departure of the density from its mean after ``STEPS`` steps, over
    the noise it started from."""
    solver = fresh_solver_for(
        "testing/minimal_compressible",
        f"case.discretization.spatial.grid=[{N_X},{N_Y}]",
        f"++case.discretization.temporal.grid={STEPS}",
        "~case.boundary_conditions",
        "++case.boundary_conditions={Periodic: {axes: [x, y]}}",
        "case.lattice.shifts=[0.0,0.0]",
        f"case.physics.parameters.dynamic_viscosity={VISCOSITY}",
        "case.collision.type=BGK",
        "++case.collision.stabilizer=null",
        # A closure with a setting is a block; one without is its type.
        "++case.equilibrium_closure.G="
        + ("{type: levermore, atol: 1e-13}" if closure == "levermore" else closure),
    )
    generator = torch.Generator().manual_seed(0)
    ones = torch.ones(1, 1, N_X, N_Y, dtype=torch.float64)

    def noise() -> torch.Tensor:
        shape = (1, 1, N_X, N_Y)
        return 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0

    observables = {
        "density": ones + AMPLITUDE * noise(),
        "velocity": torch.zeros(1, 2, N_X, N_Y, dtype=torch.float64),
        "temperature": temperature * (ones + AMPLITUDE * noise()),
    }
    density = rollout_from_observables(solver, observables, steps=STEPS)["density"][
        0, 0
    ]
    return float((density[-1] - density[-1].mean()).abs().max()) / AMPLITUDE


def test_the_energy_and_flux_closure_grows_a_cell_scale_band_at_low_viscosity() -> None:
    """Not a physical wave: an obstacle-free box at rest, 2.7 cells to the wavelength."""
    assert growth("levermore") > 1e5


def test_the_product_form_that_carries_the_flux_of_the_energy_flux_does_not() -> None:
    assert growth("extended") < 3.0


@pytest.mark.parametrize(
    ("temperature", "grows"), [(0.32, False), (0.345, True)], ids=["below", "above"]
)
def test_the_product_form_is_stable_up_to_the_critical_temperature_of_its_lattice(
    temperature: float, grows: bool
) -> None:
    """The product form's one-step operator at rest has every eigenvalue on the unit circle
    up to ``T_c = 1 - 1 / sqrt(1 + C_v / D)``: 1/3 for D2Q9 at ``gamma = 1.4`` (``C_v =
    5/2``, ``D = 2``), where a real pair leaves the circle at ``k = (pi, ky)``. 4 % below
    it the noise decays (0.3 in 100 steps), 3.5 % above it grows by 3e6
    (``docs/notes/research/levermore_g_bulk_instability.md``)."""
    amplification = growth("extended", temperature)

    assert (amplification > 1e2) is grows
