# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The interface populations the face pass recovers from the converged bar variable
(`neurde/solver/finite_volume/transport/dugks/face_pass/finalize.py`), and the source coefficients
the transport multiplies the force by (`neurde/solver/finite_volume/forcing/sources/momentum.py`).

The interface variable follows [@Kallikounis2022, Eq. 45]: it is ``phi_bar = phi - (h/2)(Omega + S)`` at ``h = dt/2``, with
``Omega = -(phi - phi_eq) / tau``.
"""

from __future__ import annotations

import pytest
import torch
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.forcing.sources.momentum import (
    bar_source_coeff,
    collide_source_coeff,
)
from neurde.solver.finite_volume.physics.compressible_fluids import (
    prandtl_energy_flux_part,
    prandtl_heat_flux_part,
)
from neurde.solver.finite_volume.transport.dugks.face_pass.finalize import (
    raw_from_bar,
    recover_raw_average_frame,
)
from tests.support.collision import (
    collision_carrier,
    collision_kinetics,
    collision_noise,
    collision_observables,
    collision_of,
)
from torch import Tensor

SHAPE = (2, 5, 3)


def draws(seed: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """A raw population, its equilibrium, a source and a relaxation time, no two entries
    alike."""
    generator = torch.Generator().manual_seed(seed)

    def uniform(low: float, high: float) -> Tensor:
        return low + (high - low) * torch.rand(
            SHAPE, generator=generator, dtype=torch.float64
        )

    return uniform(-1.0, 1.0), uniform(0.2, 1.5), uniform(-1.0, 1.0), uniform(0.02, 3.0)


@pytest.mark.parametrize("dt", (0.01, 0.2, 1.5))
@pytest.mark.parametrize("with_source", (False, True), ids=("free", "forced"))
def test_the_raw_population_is_what_eq_45_takes_to_the_bar_variable(
    dt: float, with_source: bool
) -> None:
    """
    The ``raw_from_bar`` of the forward bar variable returns the raw population.

    The forward bar variable is [@Kallikounis2022, Eq. 45] written out. The inversion
    holds at ``tau << dt`` and ``tau >> dt`` alike.
    """
    raw, eq, source, tau = draws(3)
    forcing = source if with_source else torch.zeros_like(source)
    h = 0.5 * dt
    bar = raw - 0.5 * h * (-(raw - eq) / tau + forcing)

    recovered = raw_from_bar(
        bar, eq, tau=tau, dt=dt, source=source if with_source else None
    )

    torch.testing.assert_close(recovered, raw, rtol=1e-12, atol=1e-13)


def test_a_collisionless_interface_is_the_bar_variable_plus_its_quarter_step_source() -> (
    None
):
    """``tau -> infinity``: nothing relaxes, so ``phi = phi_bar + (dt/4) S``."""
    _, eq, source, _ = draws(5)
    bar = eq + source
    tau = torch.full(SHAPE, 1e12, dtype=torch.float64)

    recovered = raw_from_bar(bar, eq, tau=tau, dt=0.3, source=source)

    torch.testing.assert_close(
        recovered, bar + 0.25 * 0.3 * source, rtol=1e-9, atol=1e-9
    )


def test_a_collision_dominated_interface_is_the_equilibrium() -> None:
    """``tau -> 0``: the interface relaxes to ``phi_eq`` however far the bar variable is
    from it."""
    raw, eq, source, _ = draws(7)
    tau = torch.full(SHAPE, 1e-9, dtype=torch.float64)

    recovered = raw_from_bar(raw, eq, tau=tau, dt=0.3, source=source)

    torch.testing.assert_close(recovered, eq, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("dt", (0.05, 1.0))
def test_the_source_coefficients_are_the_trapezoid_ones_of_the_paper(dt: float) -> None:
    """Cell collide ``2 tau dt / (2 tau + dt)`` and bar-plus ``3 tau (dt/2) / (2 tau +
    dt)``; both are ``tau``-linear when collisions dominate and reach ``dt`` and ``3 dt
    / 4`` when nothing relaxes."""
    tau = torch.tensor([1e-8, 0.05, 1.0, 1e12], dtype=torch.float64)

    collide = collide_source_coeff(tau, dt)
    bar = bar_source_coeff(tau, dt)

    torch.testing.assert_close(collide, 2.0 * tau * dt / (2.0 * tau + dt))
    torch.testing.assert_close(bar, 1.5 * tau * dt / (2.0 * tau + dt))
    assert float(collide[0]) == pytest.approx(2.0 * 1e-8, rel=1e-6)
    assert float(collide[-1]) == pytest.approx(dt, rel=1e-9)
    assert float(bar[-1]) == pytest.approx(0.75 * dt, rel=1e-9)


def test_the_face_recovery_inverts_the_bar_variable_with_the_heat_flux_at_tau_2() -> (
    None
):
    """
    The face recovery inverts the bar variable with the heat flux at ``tau_2``.

    The bar variable is [@Kallikounis2022, Eq. 45] per part, as the cell's bar-plus is built (`test_bar_plus.py`): the heat
    flux of the bar populations is divided by ``1 + dt / (4 tau_2)``, the rest by ``1 +
    dt / (4 tau)``. With ``tau`` for both the entropy mode decayed at an effective
    Prandtl number 8.8% (``Pr = 0.71``) to 15.3% (``Pr = 0.5``) off the set one.
    """
    prandtl = 0.5
    kinetics = collision_kinetics(prandtl)
    collision = collision_of(kinetics)
    rho, T = collision_observables(kinetics)
    velocity = torch.zeros_like(rho).expand(1, 2, *rho.shape[2:])
    equilibria = kinetics.equilibrium_populations(
        {"density": rho, "velocity": velocity, "temperature": T}
    )
    owner = kinetics.lattice_for(GradPopulationContract.F)
    weights, theta = owner.static_weights, owner.reference_temperature
    bar = {
        label: eq + collision_noise(eq, 51 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    parts = {
        "ft": prandtl_heat_flux_part(
            bar["ft"], owner.velocities, theta, weights, about=velocity
        ),
        "gt": prandtl_energy_flux_part(
            bar["gt"], owner.velocities, theta, weights, about=velocity
        ),
    }
    face = collision_carrier(rho, T, dict(bar), velocity=velocity)
    dt = 0.15

    recovered = recover_raw_average_frame(
        face, dt, None, kinetics=kinetics, collision=collision
    )

    tau = face.mesoscopic[collision.mass_time_key]
    tau_2 = tau / prandtl
    equilibria = kinetics.equilibrium_populations(face.observables)
    for label, eq in equilibria.items():
        excess = bar[label] - eq - parts[label]
        expected = (
            eq
            + excess / (1.0 + dt / (4.0 * tau))
            + parts[label] / (1.0 + dt / (4.0 * tau_2))
        )
        torch.testing.assert_close(recovered[label], expected, rtol=1e-10, atol=1e-12)
