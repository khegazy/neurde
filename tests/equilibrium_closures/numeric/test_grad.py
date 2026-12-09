# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric/grad.py`: the Maxwellian of a gas's observables on the
lattice's own nodes.

It is the Grad expansion of the Maxwellian, which has the moments the populations are
held to (order 3 for ``f``, 2 for ``g``) of that Maxwellian exactly: so the observables
recovered from the pair are the ones it was made at, the pressure tensor is
``rho (u u + T I)``, and the energy flux of the two populations is the gas's ``(E + p) u``.
"""

from __future__ import annotations

import torch
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.equilibria import nontranslational_capacity
from neurde.solver.finite_volume.populations.kinetics import Kinetics
from tests.support.finite_volume import finite_volume_kinetics
from torch import Tensor

GAS = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}
SPATIAL = (4, 3)


def observables(kinetics: Kinetics) -> dict[str, Tensor]:
    """A density, a velocity and a temperature near the lattice's, ``(1, C,
    *SPATIAL)``."""
    generator = torch.Generator().manual_seed(5)
    dtype = kinetics.numeric.dtype
    return {
        "density": 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype),
        "velocity": 0.3
        * torch.randn((1, 2, *SPATIAL), generator=generator, dtype=dtype),
        "temperature": 0.7
        + 0.6 * torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype),
    }


def test_the_equilibria_give_back_the_observables_they_were_made_at() -> None:
    kinetics = finite_volume_kinetics(parameters=GAS)
    state = observables(kinetics)

    populations = kinetics.equilibrium_populations(state)
    nodes = kinetics.peculiar_velocities(state["velocity"], state["temperature"])
    recovered = kinetics.observables_from_populations(populations, nodes)

    for name, value in state.items():
        torch.testing.assert_close(recovered[name], value, rtol=1e-12, atol=1e-12)


def test_the_mass_equilibrium_has_the_moments_of_the_maxwellian() -> None:
    """Through order 3, its contract: the momentum, the pressure tensor ``rho (u u + T
    I)`` and the third moment ``rho (u_a u_b u_c + T (d_ab u_c + d_ac u_b + d_bc
    u_a))``."""
    kinetics = finite_volume_kinetics(parameters=GAS)
    state = observables(kinetics)
    rho, u, T = state["density"], state["velocity"], state["temperature"]
    f = kinetics.equilibrium_populations(state)["ft"]
    c = kinetics.lattice_for(GradPopulationContract.F).velocities.to(f)

    momentum = torch.einsum("bq...,qa->ba...", f, c)
    pressure = torch.einsum("bq...,qa,qj->baj...", f, c, c)
    third = torch.einsum("bq...,qa,qj,qk->bajk...", f, c, c, c)

    torch.testing.assert_close(momentum, rho * u, rtol=1e-12, atol=1e-12)
    eye = torch.eye(2, dtype=f.dtype).view(1, 2, 2, 1, 1)
    uu = u.unsqueeze(1) * u.unsqueeze(2)
    torch.testing.assert_close(
        pressure, rho.unsqueeze(1) * (uu + T.unsqueeze(1) * eye), rtol=1e-12, atol=1e-12
    )
    u_a, u_b, u_c = (
        u.view(1, 2, 1, 1, *SPATIAL),
        u.view(1, 1, 2, 1, *SPATIAL),
        u.view(1, 1, 1, 2, *SPATIAL),
    )
    delta = torch.eye(2, dtype=f.dtype)
    thermal = (
        delta.view(1, 2, 2, 1, 1, 1) * u_c
        + delta.view(1, 2, 1, 2, 1, 1) * u_b
        + delta.view(1, 1, 2, 2, 1, 1) * u_a
    )
    expected = rho.view(1, 1, 1, 1, *SPATIAL) * (
        u_a * u_b * u_c + T.view(1, 1, 1, 1, *SPATIAL) * thermal
    )
    torch.testing.assert_close(third, expected, rtol=1e-11, atol=1e-12)


def test_the_energy_populations_carry_the_energy_flux_of_the_gas() -> None:
    """``g`` sums to the energy the translation leaves and carries it with the gas; with
    the third moment of ``f`` the two carry ``(E + p) u``, ``E = rho (C_v T + |u|^2 /
    2)`` and ``p = rho T``."""
    kinetics = finite_volume_kinetics(parameters=GAS)
    state = observables(kinetics)
    rho, u, T = state["density"], state["velocity"], state["temperature"]
    populations = kinetics.equilibrium_populations(state)
    f, g = populations["ft"], populations["gt"]
    c_f = kinetics.lattice_for(GradPopulationContract.F).velocities.to(f)
    c_g = kinetics.lattice_for(GradPopulationContract.G).velocities.to(g)

    internal = nontranslational_capacity(kinetics.Cv, 2.0) * rho * T
    torch.testing.assert_close(
        g.sum(dim=1, keepdim=True), internal, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        torch.einsum("bq...,qa->ba...", g, c_g), internal * u, rtol=1e-12, atol=1e-12
    )
    flux = 0.5 * torch.einsum("bq...,qa,qk,qk->ba...", f, c_f, c_f, c_f) + torch.einsum(
        "bq...,qa->ba...", g, c_g
    )
    energy = rho * (kinetics.Cv * T + 0.5 * (u * u).sum(dim=1, keepdim=True))
    torch.testing.assert_close(flux, (energy + rho * T) * u, rtol=1e-11, atol=1e-12)


def test_the_equilibrium_is_stationary_at_the_state_it_is_made_at() -> None:
    """Made from the observables of its own moments it is the same population: the observables it
    gives back make it again."""
    kinetics = finite_volume_kinetics(parameters=GAS)
    state = observables(kinetics)
    first = kinetics.equilibrium_populations(state)
    nodes = kinetics.peculiar_velocities(state["velocity"], state["temperature"])
    recovered = kinetics.observables_from_populations(first, nodes)

    second = kinetics.equilibrium_populations(recovered)

    for label, population in first.items():
        torch.testing.assert_close(second[label], population, rtol=1e-11, atol=1e-12)
