# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The closure of a physics: its observables as algebra on its declared moments, apart from how
a time stepper advanced the populations.

``finalize_step_observables`` is the LBM's finalize: the declared moments of the populations,
the half steps of the sources and forces the LBM carries in them (``half_step_moments``),
then the closure (``get_observables``). The closure is the part another solver
shares, so it is checked here on moments alone.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.simulation.access import kinetic_solver_of
from tests.support.solvers import (
    compressible_physics,
    fresh_solver_for,
    solver_for,
)

N = 6
NO_HALF_STEP = [
    "testing/minimal",
    "testing/minimal_weakly",
    "testing/minimal_compressible",
    "testing/minimal_mhd",
]


def physics_of(case: str) -> BasePhysics[BasePhysicsParameters]:
    physics = kinetic_solver_of(fresh_solver_for(case)).physics
    assert physics is not None
    return physics


def populations_of(
    physics: BasePhysics[BasePhysicsParameters], q: int = 9
) -> dict[str, torch.Tensor]:
    """Positive populations of the shapes the physics declares: ``(1, Q, *grid)``, a vector
    one ``(1, components, Q, *grid)``."""
    generator = torch.Generator().manual_seed(11)
    populations = {}
    for label in physics.populations.labels:
        components = physics.populations.vector_components(2).get(label)
        shape = (1, q, N, N) if components is None else (1, components, q, N, N)
        noise = torch.rand(shape, generator=generator, dtype=torch.float64)
        populations[label] = (0.5 + 0.1 * noise) / q
    return populations


@pytest.mark.parametrize("case", NO_HALF_STEP)
def test_a_finalize_with_no_source_is_the_closure_of_the_declared_moments(
    case: str,
) -> None:
    """With nothing to add a half step of, what the LBM writes is what the closure makes
    of the populations' own moments, name for name."""
    physics = physics_of(case)
    dists = populations_of(physics)
    fields = Fields.build(catalog=None, dists=dict(dists))

    physics.finalize_step_observables(fields)

    closed = physics.get_observables(physics.moments(dists))
    assert set(fields.observables) == set(closed)
    for name, value in closed.items():
        torch.testing.assert_close(fields.observables[name], value, msg=name)


def test_the_force_half_step_of_shallow_water_is_not_part_of_its_closure() -> None:
    """``h u = sum f c + F/2``: the half step moves the momentum alone; the closure of
    the bare moments is ``sum f c / h``."""
    base = physics_of("testing/minimal_swe")
    dists = populations_of(base)
    physics = ShallowWater.require(base, reader="the test")
    fields = Fields.build(catalog=None, dists=dict(dists))
    bare = physics.moments(dists)

    half = physics.half_step_moments(fields, bare)
    physics.finalize_step_observables(fields)

    source = physics.moment_source(fields, bare)
    assert source.force is not None
    assert source.force.abs().max() > 0
    torch.testing.assert_close(
        half["momentum_density"], bare["momentum_density"] + 0.5 * source.force
    )
    torch.testing.assert_close(half["height"], bare["height"])
    torch.testing.assert_close(
        fields.observables["velocity"], half["momentum_density"] / bare["height"]
    )
    closed = physics.get_observables(bare)
    torch.testing.assert_close(
        closed["velocity"], bare["momentum_density"] / bare["height"]
    )


@pytest.mark.parametrize(
    "case", ["testing/minimal_compressible", "testing/minimal_mhd"]
)
def test_a_physics_with_nothing_to_carry_has_no_half_step(case: str) -> None:
    physics = physics_of(case)
    dists = populations_of(physics)
    moments = physics.moments(dists)

    half = physics.half_step_moments(Fields.build(catalog=None), moments)

    assert half == moments


def test_the_compressible_closure_makes_the_temperature_of_the_energy_it_is_given() -> (
    None
):
    """From ``(rho, rho u, rho E)`` alone: ``u = j / rho``, ``E = Cv T + |u|^2/2`` and
    the ideal-gas pressure, with no population in sight."""
    physics = compressible_physics(solver_for("testing/minimal_compressible"))
    cv, gas_constant = (
        physics.physics_parameters.Cv,
        physics.physics_parameters.R_specific,
    )
    shape = (1, 1, 2, 2)
    density = torch.full(shape, 1.3, dtype=torch.float64)
    velocity = (
        torch.tensor([0.2, -0.1], dtype=torch.float64)
        .reshape(1, 2, 1, 1)
        .expand(1, 2, 2, 2)
    )
    temperature = torch.full(shape, 0.4, dtype=torch.float64)
    specific_energy = cv * temperature + 0.5 * (velocity**2).sum(dim=1, keepdim=True)

    closed = physics.get_observables(
        {
            "density": density,
            "momentum_density": density * velocity,
            "energy_density": density * specific_energy,
        }
    )

    torch.testing.assert_close(closed["velocity"], velocity)
    torch.testing.assert_close(closed["specific_energy"], specific_energy)
    torch.testing.assert_close(closed["temperature"], temperature)
    torch.testing.assert_close(closed["pressure"], gas_constant * density * temperature)
