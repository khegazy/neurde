# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The bar-plus half-step populations of the DUGKS face-flux scheme
(`neurde/solver/finite_volume/transport/dugks/bar_plus.py`), built here from the collide of a
`Kinetics` with no solver.

[@Kallikounis2022, Sec. III B, Eqs. 39 and 46]: the tilde transform and the bar-plus;
the Prandtl heat flux relaxes at ``tau_2 = tau / Pr`` [@Kallikounis2024].
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from neurde.fields import Fields
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.collision.collision import FiniteVolumeCollision
from neurde.solver.finite_volume.physics.compressible_fluids import (
    prandtl_energy_flux_part,
    prandtl_heat_flux_part,
)
from neurde.solver.finite_volume.transport.dugks.bar_plus import bar_plus_from_tilde
from tests.support.collision import (
    collision_carrier,
    collision_kinetics,
    collision_noise,
    collision_observables,
    collision_of,
    collision_tau,
)
from torch import Tensor


def at_rest(rho: Tensor, T: Tensor) -> dict[str, Tensor]:
    """The observables of a gas at rest with density *rho* and temperature *T*."""
    return {
        "density": rho,
        "velocity": torch.zeros_like(rho).expand(-1, 2, *rho.shape[2:]),
        "temperature": T,
    }


def carrier_at_rest(rho: Tensor, T: Tensor, dists: dict[str, Tensor]) -> Fields:
    """A carrier of *dists* with the observables of a gas at rest."""
    return collision_carrier(rho, T, dists, velocity=at_rest(rho, T)["velocity"])


def bar_plus_of(
    collision: FiniteVolumeCollision,
    fields: Fields,
    equilibria: dict[str, Tensor],
    dt: Tensor,
    sf: Tensor | None = None,
    sg: Tensor | None = None,
    centering: Literal["explicit", "trapezoid", "characteristic"] = "explicit",
) -> dict[str, Tensor]:
    """The bar-plus populations of the step the collision stages, as the transport's
    ``prepare`` builds them."""
    collided = collision.collide_populations(fields, equilibria, dt, sf, sg)
    return bar_plus_from_tilde(
        fields,
        equilibria,
        heat=collided.heat,
        taus=collided.taus,
        mass_label=collision.kinetics.populations.mass_label,
        dt=dt,
        sources=collided.sources,
        force_centering=centering,
    )


@pytest.mark.parametrize("dt", (0.01, 0.1, 0.4))
@pytest.mark.parametrize("prandtl", (1.0, 0.71), ids=("Pr1", "Pr0.71"))
def test_bar_plus_is_eq_46_at_h_half_dt_on_the_tilde_populations(
    prandtl: float, dt: float
) -> None:
    """``(4 tau - dt) / (2 (2 tau + dt)) tilde + 3 dt / (2 (2 tau + dt)) eq`` (the state
    table's row 5), and the two steps -- invert [@Kallikounis2022, Eq. 39], take
    [@Kallikounis2022, Eq. 46] -- give it with each part at the time it relaxes at: the
    heat flux at ``tau / Pr``."""
    kinetics = collision_kinetics(prandtl)
    collision = collision_of(kinetics)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    tilde = {
        label: eq + collision_noise(eq, seed)
        for seed, (label, eq) in enumerate(equilibria.items())
    }
    fields = carrier_at_rest(rho, T, tilde)
    collision.viscous_time(fields, 1.0)
    tau = fields.mesoscopic[collision.mass_time_key]
    heat = kinetics.physics.heat_flux(fields, kinetics)

    bar_plus = bar_plus_from_tilde(
        fields,
        equilibria,
        heat=heat,
        taus=collision.population_taus(fields, dt),
        mass_label=kinetics.populations.mass_label,
        dt=dt,
    )

    def two_steps(part: Tensor, tau_part: Tensor) -> Tensor:
        # [@Kallikounis2022, Eq. 39], less the equilibrium
        phi = part / (1.0 + dt / (2.0 * tau_part))
        # [@Kallikounis2022, Eq. 46], less the equilibrium
        return (1.0 - dt / (4.0 * tau_part)) * phi

    for label, eq in equilibria.items():
        excess = tilde[label] - eq
        if heat is None:
            expected = eq + two_steps(excess, tau)
            fused = ((4.0 * tau - dt) * tilde[label] + 3.0 * dt * eq) / (
                2.0 * (2.0 * tau + dt)
            )
            torch.testing.assert_close(bar_plus[label], fused, rtol=1e-12, atol=1e-14)
        else:
            part = heat.parts[label]
            expected = eq + two_steps(excess - part, tau) + two_steps(part, heat.tau)
        torch.testing.assert_close(bar_plus[label], expected, rtol=1e-12, atol=1e-14)


def test_an_equilibrium_carrier_has_the_equilibrium_for_its_bar_plus() -> None:
    """Nothing relaxes, at any Prandtl (the equilibrium has no heat-flux part)."""
    for prandtl in (1.0, 0.71):
        kinetics = collision_kinetics(prandtl)
        rho, T = collision_observables(kinetics)
        equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
        fields = carrier_at_rest(rho, T, dict(equilibria))

        bar_plus = bar_plus_of(
            collision_of(kinetics),
            fields,
            equilibria,
            torch.tensor(0.1, dtype=torch.float64),
        )

        assert set(bar_plus) == set(equilibria)
        for label, eq in equilibria.items():
            torch.testing.assert_close(bar_plus[label], eq, rtol=0.0, atol=1e-12)


def test_a_unit_prandtl_carrier_has_the_bar_plus_factor_of_eq_46() -> None:
    """With one relaxation time, ``bar_plus = eq + (4 tau - dt) / (2 (2 tau + dt))
    delta`` ([@Kallikounis2022, Eq. 46]), ``delta = tilde - eq``, per population."""
    kinetics = collision_kinetics(1.0)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    delta = {
        label: collision_noise(eq, 5 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    fields = carrier_at_rest(
        rho, T, {label: equilibria[label] + delta[label] for label in delta}
    )
    dt = torch.tensor(0.15, dtype=torch.float64)

    bar_plus = bar_plus_of(collision_of(kinetics), fields, equilibria, dt)

    tau = collision_tau(rho, T)
    bar_a = (4.0 * tau - dt) / (2.0 * (2.0 * tau + dt))
    for label, eq in equilibria.items():
        torch.testing.assert_close(
            bar_plus[label], eq + bar_a * delta[label], rtol=1e-12, atol=1e-14
        )


def test_the_heat_flux_part_of_the_bar_plus_has_the_factor_of_tau_2() -> None:
    prandtl = 0.71
    kinetics = collision_kinetics(prandtl)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    owner = kinetics.lattice_for(GradPopulationContract.F)
    weights = owner.static_weights
    theta = owner.reference_temperature
    parts = {
        "ft": prandtl_heat_flux_part(
            equilibria["ft"] + collision_noise(equilibria["ft"], 31),
            owner.velocities,
            theta,
            weights,
            about=at_rest(rho, T)["velocity"],
        ),
        "gt": prandtl_energy_flux_part(
            equilibria["gt"] + collision_noise(equilibria["gt"], 32),
            owner.velocities,
            theta,
            weights,
            about=at_rest(rho, T)["velocity"],
        ),
    }
    fields = carrier_at_rest(
        rho, T, {label: equilibria[label] + parts[label] for label in parts}
    )
    dt = torch.tensor(0.15, dtype=torch.float64)

    collision = collision_of(kinetics)
    bar_plus = bar_plus_of(collision, fields, equilibria, dt)

    tau_2 = fields.mesoscopic[collision.mass_time_key] / prandtl
    bar_a_2 = (4.0 * tau_2 - dt) / (2.0 * (2.0 * tau_2 + dt))
    for label, eq in equilibria.items():
        torch.testing.assert_close(
            bar_plus[label], eq + bar_a_2 * parts[label], rtol=1e-10, atol=1e-12
        )


@pytest.mark.parametrize("centering", ("explicit", "trapezoid", "characteristic"))
def test_the_sources_enter_the_bar_plus_unless_centering_defers_them(
    centering: Literal["explicit", "trapezoid", "characteristic"],
) -> None:
    """``3 tau (dt/2) / (2 tau + dt) S`` on the bar-plus; in characteristic mode it is
    source-free (the face pass samples the force at both ends)."""
    kinetics = collision_kinetics(1.0)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    dists = {
        label: eq + collision_noise(eq, 41 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    sf = collision_noise(equilibria["ft"], 51)
    sg = collision_noise(equilibria["gt"], 52)
    dt = torch.tensor(0.15, dtype=torch.float64)
    collision = collision_of(kinetics)

    free = bar_plus_of(
        collision,
        carrier_at_rest(rho, T, dict(dists)),
        equilibria,
        dt,
        centering=centering,
    )
    driven = bar_plus_of(
        collision,
        carrier_at_rest(rho, T, dict(dists)),
        equilibria,
        dt,
        sf,
        sg,
        centering,
    )

    tau = collision_tau(rho, T)
    bar_coeff = 3.0 * tau * (0.5 * dt) / (2.0 * tau + dt)
    for label, source in (("ft", sf), ("gt", sg)):
        expected = (
            torch.zeros_like(source)
            if centering == "characteristic"
            else bar_coeff * source
        )
        torch.testing.assert_close(
            driven[label] - free[label], expected, rtol=1e-10, atol=1e-13
        )


def test_a_population_with_a_time_of_its_own_takes_the_source_share_of_that_time() -> (
    None
):
    """
    The source enters each population by ``3 tau_label (dt/2) / (2 tau_label + dt)``:

    ``gt`` relaxes at three times the time the shared ``tau`` is, and its source is
    weighted by its own.
    """
    kinetics = collision_kinetics(1.0)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    tau = collision_tau(rho, T)
    taus = {"ft": tau, "gt": 3.0 * tau}
    sources = {
        label: collision_noise(equilibria[label], 61 + i)
        for i, label in enumerate(taus)
    }
    dt = torch.tensor(0.15, dtype=torch.float64)

    def built(driven: bool) -> dict[str, Tensor]:
        return bar_plus_from_tilde(
            carrier_at_rest(rho, T, dict(equilibria)),
            equilibria,
            heat=None,
            taus=taus,
            mass_label=kinetics.populations.mass_label,
            dt=dt,
            sources=sources if driven else None,
        )

    free, driven = built(False), built(True)

    for label, source in sources.items():
        weight = 3.0 * taus[label] * (0.5 * dt) / (2.0 * taus[label] + dt)
        torch.testing.assert_close(
            driven[label] - free[label], weight * source, rtol=1e-12, atol=1e-14
        )
