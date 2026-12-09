# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The realizability of the compressible MHD state: the flux, the wave speed and the set the
finite-volume solver's limiter keeps a cell in.

The flux written out for the limiter is the one the populations' equilibria carry in their
first moment, so it is checked against the ideal-MHD oracle (and the cleaning terms) and
against the first moment of the populations on the nodes of the lattice; the speed is the fast
magnetosonic speed along the axis against the closed form; the set is what makes a pressure.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from neurde.fields import Fields
from neurde.physics_schemes.compressible_mhd.realizability import MhdRealizability
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from tests.physics_schemes.compressible_mhd.test_compressible_mhd import (
    CLEANING_SPEED,
    GAMMA,
    finite_volume_fields,
    psi_state,
)
from tests.support import vlbm_oracle

N = 6


def state_of() -> tuple[
    dict[str, torch.Tensor], MhdRealizability, Fields, Mapping[str, torch.Tensor]
]:
    """The cleaning state on a finite-volume solver: the conserved quantities its
    populations carry, the physics' realizability, the carrier and the nodes of the
    lattice."""
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{N},{N}]",),
            psi_state(N),
        )
        realizability = solver.physics.realizability()
        assert isinstance(realizability, MhdRealizability)
        assert isinstance(solver.transport, DugksTransport)
        limiter = solver.transport.limiter
        assert limiter is not None
        nodes = solver.kinetics.population_velocities(
            fields.observables["velocity"], fields.observables["temperature"]
        )
        populations = solver.kinetics.populations.subset(fields.dists)
        return limiter.moments_of(populations, nodes), realizability, fields, nodes


def test_the_flux_is_the_first_moment_of_the_populations() -> None:
    """``sum_i f_i v_i`` of each population, on the nodes of the lattice, is the flux of
    the quantity it carries along each axis, for the five quantities: the density, the
    momentum, the energy with the cleaning terms, the field and ``psi``."""
    state, realizability, fields, nodes = state_of()
    labels = {"density": "ft", "momentum_density": "mt", "energy_density": "gt"}
    labels |= {"magnetic_field": "ht", "psi": "pt"}
    for axis in range(2):
        flux = realizability.flux(state, axis)
        for name, label in labels.items():
            population = fields.dists[label]
            velocity = nodes[label][:, :, axis]
            first = (
                (population * velocity.unsqueeze(1)).sum(dim=2)
                if name in {"momentum_density", "magnetic_field"}
                else (population * velocity).sum(dim=1, keepdim=True)
            )
            torch.testing.assert_close(
                flux[name],
                first,
                rtol=1e-12,
                atol=1e-13,
                msg=lambda m, name=name, axis=axis: f"{name} along {axis}: {m}",
            )


def test_the_flux_is_the_flux_of_ideal_mhd_with_the_cleaning_terms() -> None:
    """Against the written-out ideal-MHD flux of the oracle: ``psi`` adds ``psi delta_ka``
    to the field's, ``psi B_a`` to the energy's, and ``c_h^2 B_a`` is the flux of
    ``psi``."""
    state, realizability, *_ = state_of()
    psi = state["psi"][0, 0]
    magnetic = state["magnetic_field"][0]
    q = torch.stack(
        [
            state["density"][0, 0],
            *state["momentum_density"][0],
            state["energy_density"][0, 0] - psi * psi / (2.0 * CLEANING_SPEED**2),
            *magnetic,
        ]
    )
    expected = vlbm_oracle.fluxes(list(q), GAMMA)
    for axis in range(2):
        flux = realizability.flux(state, axis)
        torch.testing.assert_close(flux["density"][0, 0], expected[0][axis])
        for k in range(2):
            torch.testing.assert_close(
                flux["momentum_density"][0, k], expected[1 + k][axis]
            )
            torch.testing.assert_close(
                flux["magnetic_field"][0, k],
                expected[4 + k][axis] + (psi if k == axis else 0.0),
            )
        torch.testing.assert_close(
            flux["energy_density"][0, 0],
            expected[3][axis] + psi * magnetic[axis],
        )
        torch.testing.assert_close(
            flux["psi"][0, 0], CLEANING_SPEED**2 * magnetic[axis]
        )


def test_the_speed_is_the_transport_speed_and_the_fast_magnetosonic_speed() -> None:
    """``|u_a| + c_f`` with ``c_f^2 = (c^2 + b^2 + sqrt((c^2 + b^2)^2 - 4 c^2 b_a^2)) / 2``,
    ``c^2 = gamma p / rho`` and ``b = B / sqrt(rho)``, against the closed form, where the
    cleaning waves are slower; and the cleaning speed where it is faster."""
    state, realizability, fields, _ = state_of()
    observables = fields.observables
    rho = observables["density"]
    u, b, p = (
        observables["velocity"],
        observables["magnetic_field"],
        observables["pressure"],
    )
    c2 = GAMMA * p / rho
    b2 = (b * b).sum(dim=1, keepdim=True) / rho
    for axis in range(2):
        ba2 = b[:, axis : axis + 1] ** 2 / rho
        fast = torch.sqrt(0.5 * (c2 + b2 + torch.sqrt((c2 + b2) ** 2 - 4.0 * c2 * ba2)))
        expected = u[:, axis : axis + 1].abs() + torch.clamp(fast, min=CLEANING_SPEED)
        torch.testing.assert_close(realizability.speed(state, axis), expected)
        assert bool((realizability.speed(state, axis) > fast).all())


def test_a_cell_is_realizable_where_the_total_energy_leaves_an_internal_energy() -> (
    None
):
    """The density above the floor and the energy above the kinetic, magnetic and ``psi``
    energy by a share of itself: each of the two, broken in turn in one cell, makes that
    cell and no other unrealizable."""
    state, realizability, *_ = state_of()
    assert bool(realizability.admissible(state).all())
    broken = {
        "density": lambda s: s["density"].index_fill_(-1, torch.tensor([2]), 0.0),
        "energy_density": lambda s: s["energy_density"].index_fill_(
            -1, torch.tensor([2]), 0.0
        ),
    }
    for name, spoil in broken.items():
        spoiled = {k: v.clone() for k, v in state.items()}
        spoil(spoiled)
        ok = realizability.admissible(spoiled)
        assert bool((~ok).any()), name
        assert bool(ok[..., :2].all()) and bool(ok[..., 3:].all()), name


def test_the_entropy_is_the_internal_energy_over_the_density_to_the_gamma() -> None:
    """``e rho^(-gamma)`` of the internal energy per volume the closure takes for the
    pressure: the pressure over ``(gamma - 1)``. It is the same on every state of one
    isentrope, ``p = K rho^gamma``."""
    state, realizability, fields, _ = state_of()
    rho, p = fields.observables["density"], fields.observables["pressure"]
    torch.testing.assert_close(
        realizability.entropy(state),
        p / (GAMMA - 1.0) * rho**-GAMMA,
        rtol=1e-12,
        atol=0.0,
    )
    # the state of the same isentrope at three times the density, moving as fast
    kinetic = (
        0.5
        * (state["momentum_density"] ** 2).sum(dim=1, keepdim=True)
        / state["density"]
    )
    internal = p / (GAMMA - 1.0)
    denser = {
        **state,
        "density": 3.0 * state["density"],
        "momentum_density": 3.0 * state["momentum_density"],
        "energy_density": state["energy_density"]
        + 2.0 * kinetic
        + (3.0**GAMMA - 1.0) * internal,
    }
    torch.testing.assert_close(
        realizability.entropy(denser),
        realizability.entropy(state),
        rtol=1e-12,
        atol=0.0,
    )
