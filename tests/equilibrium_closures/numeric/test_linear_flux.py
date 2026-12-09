# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The linear flux closures of the finite-volume MHD populations
(`neurde.equilibrium_closures.numeric.linear_flux`): each population has the conserved
variable ``Q`` of its law as its zeroth moment and the flux ``Phi`` of the law as its
first, so that the relaxation of the populations delivers ``d_t Q + div Phi = 0``
([@Bukreev2026]).

The expectations are the variables and fluxes of ideal MHD with divergence cleaning
([@Dedner2002]; [@Tomida2026]) written out here, summed over the lattice nodes with no
code of the closures.
"""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import solver_for

GRID = 4
F64 = torch.float64


@pytest.fixture(scope="module")
def solver() -> FiniteVolumeSolver:
    return finite_volume_solver(
        solver_for("testing/minimal_compressible_mhd_finite_volume")
    )


def observables(dim: int) -> dict[str, torch.Tensor]:
    """A smooth state of every variable the MHD closures read."""
    generator = torch.Generator().manual_seed(3)

    def field(channels: int, base: float, scale: float) -> torch.Tensor:
        noise = torch.rand(1, channels, GRID, GRID, generator=generator)
        return (base + scale * noise).to(F64)

    return {
        "density": field(1, 1.0, 0.2),
        "pressure": field(1, 0.6, 0.1),
        "temperature": field(1, 0.6, 0.1),
        "velocity": field(dim, 0.0, 0.2) - 0.1,
        "magnetic_field": field(dim, 0.0, 0.3) - 0.15,
        "psi": field(1, 0.0, 0.2) - 0.1,
    }


def variable_and_flux(
    label: str, m: dict[str, torch.Tensor], gamma: float, factor: float, speed: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Q, Phi)`` of the population *label*: ``Q`` is ``(B, n, *s)`` and ``Phi[b, k,
    a]`` of component ``k`` along axis ``a`` is ``(B, n, D, *s)``."""
    rho, u, B, p, psi = (
        m["density"],
        m["velocity"],
        m["magnetic_field"],
        m["pressure"],
        m["psi"],
    )
    dim = u.shape[1]
    eye = torch.eye(dim, dtype=F64).view(1, dim, dim, 1, 1)
    magnetic = 0.5 * (B * B).sum(dim=1, keepdim=True)
    match label:
        case "ft":
            return rho, (rho * u).unsqueeze(1)
        case "mt":
            momentum = rho * u
            flux = (
                momentum.unsqueeze(2) * u.unsqueeze(1)
                + (p + magnetic).unsqueeze(1) * eye
                - B.unsqueeze(2) * B.unsqueeze(1)
            )
            return momentum, flux
        case "gt":
            energy = (
                p / (gamma - 1.0)
                + 0.5 * rho * (u * u).sum(dim=1, keepdim=True)
                + magnetic
            )
            flux = (
                (energy + p + magnetic) * u
                - B * (u * B).sum(dim=1, keepdim=True)
                + psi * B
            )
            return energy + factor * psi * psi, flux.unsqueeze(1)
        case "ht":
            flux = (
                B.unsqueeze(2) * u.unsqueeze(1)
                - u.unsqueeze(2) * B.unsqueeze(1)
                + psi.unsqueeze(1) * eye
            )
            return B, flux
    return psi, (speed * speed * B).unsqueeze(1)


@pytest.mark.parametrize("label", ["ft", "mt", "gt", "ht", "pt"])
def test_a_population_has_the_variable_of_its_law_and_its_flux_as_its_moments(
    solver: FiniteVolumeSolver, label: str
) -> None:
    dim = solver.context.grid.D
    state = observables(dim)
    parameters = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters, reader="the linear flux closures"
    )
    equilibrium = solver.equilibria[label]
    nodes = equilibrium.lattice.grad_abscissae.to(F64)

    populations = solver.equilibrium_at_observables(label, state, context="test")

    q, flux = variable_and_flux(
        label,
        state,
        float(parameters.specific_heat_ratio),
        float(parameters.psi_energy_factor),
        float(parameters.cleaning_speed),
    )
    # A vector population is ``(B, D, Q, *s)``, a scalar one ``(B, Q, *s)``.
    held = populations if equilibrium.vector else populations.unsqueeze(1)
    torch.testing.assert_close(held.sum(dim=2), q, rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(
        torch.einsum("bkq...,qa->bka...", held, nodes),
        flux,
        rtol=1e-12,
        atol=1e-13,
    )
