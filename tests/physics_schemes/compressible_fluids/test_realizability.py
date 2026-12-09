# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The realizability of the compressible gas state: the flux, the wave speed and the set the
finite-volume solver's limiter keeps a cell in.

The flux is the Euler flux of an ideal gas written out; the speed is ``|u_a| + c``; the set
is a density and an internal energy above their floors; the entropy is the one that is
constant along an isentrope, ``e rho^(-gamma)`` of the internal energy per volume.
"""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.compressible_fluids.realizability import GasRealizability
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import solver_for

GAMMA = 1.4
GRID = (4, 4)


def gas() -> tuple[GasRealizability, dict[str, torch.Tensor]]:
    """The realizability of a two-dimensional gas, and a state of it that varies from cell
    to cell: positive density, a velocity, a pressure."""
    solver = solver_for(
        "testing/finite_volume_2d_uniform", "case.discretization.spatial.grid=[4,4]"
    )
    realizability = finite_volume_solver(solver).physics.realizability()
    assert isinstance(realizability, GasRealizability)
    generator = torch.Generator().manual_seed(3)
    shape = (1, 1, *GRID)
    density = 0.5 + torch.rand(shape, generator=generator, dtype=torch.float64)
    velocity = torch.rand((1, 2, *GRID), generator=generator, dtype=torch.float64) - 0.5
    pressure = 0.2 + torch.rand(shape, generator=generator, dtype=torch.float64)
    return realizability, {
        "density": density,
        "momentum_density": density * velocity,
        "energy_density": pressure / (GAMMA - 1.0)
        + 0.5 * density * (velocity**2).sum(dim=1, keepdim=True),
    }


@pytest.mark.parametrize("axis", [0, 1])
def test_the_flux_is_the_euler_flux_of_the_state(axis: int) -> None:
    """``(m_a, m u_a + p delta_a, (E + p) u_a)`` of ``(rho, m, E)``, written out."""
    realizability, state = gas()
    rho, momentum, energy = (
        state["density"],
        state["momentum_density"],
        state["energy_density"],
    )
    u = momentum / rho
    p = (GAMMA - 1.0) * (energy - 0.5 * rho * (u**2).sum(dim=1, keepdim=True))
    flux = realizability.flux(state, axis)
    torch.testing.assert_close(flux["density"], momentum[:, axis : axis + 1])
    expected = momentum * u[:, axis : axis + 1]
    expected[:, axis] += p[:, 0]
    torch.testing.assert_close(flux["momentum_density"], expected)
    torch.testing.assert_close(
        flux["energy_density"], (energy + p) * u[:, axis : axis + 1]
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_the_speed_is_the_transport_speed_and_the_sound_speed(axis: int) -> None:
    realizability, state = gas()
    rho, momentum = state["density"], state["momentum_density"]
    u = momentum / rho
    p = (GAMMA - 1.0) * (
        state["energy_density"] - 0.5 * rho * (u**2).sum(dim=1, keepdim=True)
    )
    torch.testing.assert_close(
        realizability.speed(state, axis),
        u[:, axis : axis + 1].abs() + (GAMMA * p / rho).sqrt(),
    )


def test_a_cell_is_realizable_where_it_has_a_density_and_an_internal_energy() -> None:
    """The state is, and it is not once the density falls below the floor, the total
    energy is the kinetic one (no internal energy) or less (a negative one)."""
    realizability, state = gas()
    assert bool(realizability.admissible(state).all())
    kinetic = (
        0.5
        * (state["momentum_density"] ** 2).sum(dim=1, keepdim=True)
        / state["density"]
    )
    for name, value in (
        ("density", torch.zeros_like(state["density"])),
        ("energy_density", kinetic),
        ("energy_density", 0.5 * kinetic),
    ):
        assert not bool(realizability.admissible({**state, name: value}).any())


def test_a_cell_below_the_density_floor_is_not_realizable_whatever_its_energy() -> None:
    """A gas at rest with plenty of internal energy but less than the floor of
    density."""
    realizability, state = gas()
    thin = {
        "density": torch.full_like(
            state["density"], 0.5 * realizability.physics.numeric.floor
        ),
        "momentum_density": torch.zeros_like(state["momentum_density"]),
        "energy_density": state["energy_density"],
    }
    assert not bool(realizability.admissible(thin).any())
    assert bool(realizability.admissible({**thin, "density": state["density"]}).all())


def test_the_entropy_is_the_same_on_a_state_of_the_same_isentrope() -> None:
    """``p = K rho^gamma`` at three times the density, moving as fast as before, has the
    entropy of the state: the exponent of the density is ``-gamma`` for an internal energy
    per volume, and a state of lower entropy has less."""
    realizability, state = gas()
    kinetic = (
        0.5
        * (state["momentum_density"] ** 2).sum(dim=1, keepdim=True)
        / state["density"]
    )
    internal = state["energy_density"] - kinetic
    denser = {
        "density": 3.0 * state["density"],
        "momentum_density": 3.0 * state["momentum_density"],
        "energy_density": 3.0 * kinetic + 3.0**GAMMA * internal,
    }
    torch.testing.assert_close(
        realizability.entropy(denser),
        realizability.entropy(state),
        rtol=1e-12,
        atol=0.0,
    )
    hotter = {**state, "energy_density": kinetic + 2.0 * internal}
    assert bool((realizability.entropy(hotter) > realizability.entropy(state)).all())
