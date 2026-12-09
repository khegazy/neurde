# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Wu momentum population source
(`neurde/solver/finite_volume/forcing/sources/momentum.py`)."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.solver.finite_volume.forcing.sources.momentum import (
    bar_source_coeff,
    collide_source_coeff,
    momentum_acceleration,
    momentum_population_source,
    stress_population_source,
)
from tests.support.finite_volume import finite_volume_kinetics
from tests.support.forcing_audit import (
    discrete_population_moments,
    max_abs,
)
from tests.support.forcing_probe import (
    recover_observables_from_populations,
)


def test_momentum_source_on_f_couples_temperature(uniform_cell, d2q16_lattice):
    F = torch.zeros_like(uniform_cell.u)
    F[:, 0] = 0.1
    G = momentum_acceleration(F, uniform_cell.rho)
    sf = momentum_population_source(
        peculiar=uniform_cell.peculiar_f,
        acceleration=G,
        feq=uniform_cell.f,
        temperature=uniform_cell.temperature,
        r_specific=1.0,
    )
    f2 = uniform_cell.f + sf
    _, u0, T0 = recover_observables_from_populations(
        Cv=1.0,
        f=uniform_cell.f,
        g=uniform_cell.g,
        peculiar_f=uniform_cell.peculiar_f,
    )
    _, u1, T1 = recover_observables_from_populations(
        Cv=1.0,
        f=f2,
        g=uniform_cell.g,
        peculiar_f=uniform_cell.peculiar_f,
    )
    assert float(u1[:, 0].mean()) > float(u0[:, 0].mean()) + 1e-4
    assert float((T1 - T0).abs().max()) > 1e-8


def test_momentum_source_has_zero_mass(d2q16_lattice):
    lattice = d2q16_lattice
    rho = torch.ones(1, 1, 4, 4, dtype=torch.float64)
    temperature = torch.full_like(rho, 0.5)
    feq = rho * lattice.static_weights.view(1, -1, 1, 1)
    force = torch.zeros(1, 2, 4, 4)
    force[:, 0] = 0.1
    acceleration = momentum_acceleration(force, rho)
    sf = momentum_population_source(
        peculiar=finite_volume_kinetics().relative_velocities(
            torch.zeros_like(acceleration), temperature
        ),
        acceleration=acceleration,
        feq=feq,
        temperature=temperature,
        r_specific=1.0,
    )
    assert sf.shape == feq.shape
    assert torch.allclose(sf.sum(dim=1), torch.zeros_like(rho.squeeze(1)), atol=1e-12)


def test_force_coefficients_match_paper_ratios():
    tau = torch.tensor([0.8], dtype=torch.float64)
    dt = 0.1
    collide = collide_source_coeff(tau, dt)
    bar = bar_source_coeff(tau, dt)
    denom = 2.0 * 0.8 + dt
    assert float(collide.item()) == pytest.approx(2.0 * 0.8 * dt / denom)
    assert float(bar.item()) == pytest.approx(3.0 * 0.8 * (0.5 * dt) / denom)


@pytest.mark.parametrize(
    ("velocity", "temperature"),
    [((0.0, 0.0), 1.0), ((0.2, -0.1), 1.0), ((0.0, 0.0), 1.3), ((0.5, 0.2), 0.7)],
)
def test_the_source_has_the_force_for_momentum_and_its_work_for_energy_at_any_state(
    velocity: tuple[float, float], temperature: float
) -> None:
    """
    On the nodes of the lattice the source of an equilibrium gas adds no mass, ``F`` of
    momentum and ``u .

    F`` of energy, whatever ``u`` and ``T``.
    """
    shape = (1, 1, 3, 3)
    rho = torch.full(shape, 1.7, dtype=torch.float64)
    T = torch.full(shape, temperature, dtype=torch.float64)
    u = torch.zeros(1, 2, 3, 3, dtype=torch.float64)
    u[:, 0], u[:, 1] = velocity
    force = torch.zeros_like(u)
    force[:, 0], force[:, 1] = 0.15, 0.05
    kinetics = finite_volume_kinetics()
    nodes = kinetics.peculiar_velocities(u, T)
    feq = kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": T}
    )["ft"]

    sf = momentum_population_source(
        peculiar=kinetics.relative_velocities(u, T),
        acceleration=momentum_acceleration(force, rho),
        feq=feq,
        temperature=T,
        r_specific=1.0,
    )

    moments = discrete_population_moments(sf, nodes)
    assert max_abs(moments.zeroth) < 1e-12
    torch.testing.assert_close(moments.momentum, force, atol=1e-12, rtol=0)
    energy = 0.5 * (sf * (nodes * nodes).sum(dim=2)).sum(dim=1, keepdim=True)
    torch.testing.assert_close(
        energy, (u * force).sum(dim=1, keepdim=True), atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("temperature", (0.7, 1.0, 1.3))
def test_the_stress_source_adds_only_a_heat_flux_of_the_force_on_the_stress(
    d2q16_lattice, temperature: float
) -> None:
    """
    ``-G .

    grad_xi f_neq`` at third order adds no mass, momentum, energy or stress, and
    ``G_a Pi_bc + G_b Pi_ac + G_c Pi_ab`` to the third moment, ``Pi`` the physical stress
    of ``f_neq`` (the transformed populations' distance from ``feq`` over ``1 + dt / 2 tau``).
    """
    generator = torch.Generator().manual_seed(11)
    shape = (1, 1, 3, 3)
    rho = torch.full(shape, 1.2, dtype=torch.float64)
    T = torch.full(shape, temperature, dtype=torch.float64)
    u = torch.zeros(1, 2, 3, 3, dtype=torch.float64)
    weights = d2q16_lattice.static_weights.view(1, -1, 1, 1)
    feq = rho * weights
    f = feq + 0.02 * weights * torch.randn(
        feq.shape, dtype=torch.float64, generator=generator
    )
    G = torch.zeros_like(u)
    G[:, 0], G[:, 1] = 0.15, -0.05
    tau = torch.full(shape, 0.37, dtype=torch.float64)
    dt = 0.09

    source = stress_population_source(
        lattice=d2q16_lattice,
        f=f,
        feq=feq,
        acceleration=G,
        temperature=T,
        tau=tau,
        dt=dt,
    )

    scale = math.sqrt(temperature)
    c = scale * d2q16_lattice.velocities.to(torch.float64).view(1, -1, 2, 1, 1)
    f_neq = (f - feq) * (2 * tau / (2 * tau + dt))
    pi = torch.einsum("nq...,nqa...,nqc...->nac...", f_neq, c, c)
    assert max_abs(source.sum(dim=1)) < 1e-12
    assert max_abs((source.unsqueeze(2) * c).sum(dim=1)) < 1e-12
    second = torch.einsum("nq...,nqa...,nqc...->nac...", source, c, c)
    assert max_abs(second) < 1e-12
    third = torch.einsum("nq...,nqa...,nqb...,nqc...->nabc...", source, c, c, c)
    expected = (
        torch.einsum("na...,nbc...->nabc...", G, pi)
        + torch.einsum("nb...,nac...->nabc...", G, pi)
        + torch.einsum("nc...,nab...->nabc...", G, pi)
    )
    torch.testing.assert_close(third, expected, atol=1e-12, rtol=0)


def test_the_stress_source_vanishes_at_equilibrium(d2q16_lattice) -> None:
    shape = (1, 1, 3, 3)
    rho = torch.ones(shape, dtype=torch.float64)
    feq = rho * d2q16_lattice.static_weights.view(1, -1, 1, 1)
    G = torch.zeros(1, 2, 3, 3, dtype=torch.float64)
    G[:, 0] = 0.3

    source = stress_population_source(
        lattice=d2q16_lattice,
        f=feq.clone(),
        feq=feq,
        acceleration=G,
        temperature=rho,
        tau=torch.full(shape, 0.5, dtype=torch.float64),
        dt=0.1,
    )

    assert max_abs(source) == 0.0
