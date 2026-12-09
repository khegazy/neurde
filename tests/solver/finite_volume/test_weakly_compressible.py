# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume DUGKS on the weakly compressible isothermal physics: one population on
the lattice's own nodes [@Guo2013].

The real solver steps the physics' own `finite_volume` population model; what the two-population
ideal gas gives a step (an energy, a temperature to recover) is absent, and
what that absence leaves the step is asked of it here.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    finite_volume_solver,
)
from tests.support.solvers import (
    fresh_solver_for,
    solver_default_dtype,
    solver_for,
)

CASE = "testing/finite_volume_weakly_compressible_2d"
BOX = 32
"""The cells along a side of the case's periodic box (its length is the same in
cells)."""


def test_a_taylor_green_mode_decays_at_the_viscous_rate_of_the_physics() -> None:
    """
    The shear mode ``exp(-2 nu k^2 t)`` (``k = 2 pi / L``) of the case's seed, with the
    physics' lattice viscosity: the step relaxes at the physics' time, recovers the
    velocity from the one population and holds the mass of a periodic box to roundoff.

    The second-order step with a limited slope damps within a few percent of the exact
    rate (the 4 % bound is that and no more: a relaxation time off by a factor, or an
    equilibrium that ignores the velocity, is far outside it).
    """
    run_cfg = compose_case(CASE)
    solver = fresh_solver_for(CASE)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        seed = fields.observables["velocity"].clone()
        mass = fields.dists["ft"].sum()
        final = solver(fields, pred_length=300, save_results=False)

    assert solver.physics is not None
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    nu = float(viscosity)
    time = float(final.observables["time"])
    amplitude = float(
        (final.observables["velocity"] * seed).sum() / (seed * seed).sum()
    )
    exact = math.exp(-2.0 * nu * (2.0 * math.pi / BOX) ** 2 * time)
    assert 0.3 < exact < 0.7, "the window must be one the decay is measured in"
    assert amplitude == pytest.approx(exact, rel=0.04)
    assert float(final.dists["ft"].sum() / mass) == pytest.approx(1.0, abs=1e-12)


def test_the_mass_of_a_periodic_box_is_conserved_to_the_last_bit() -> None:
    """
    The periodic faces telescope, ``a + b == 1`` exactly (`collide_coefficients`) and
    the lattice weights sum to 1 exactly (`polish_weights`), so nothing is left to
    drift:

    200 steps of a 9216-population box, summed with ``fsum`` since a float sum has the
    resolution of the drift, hold the mass to a few ulp. Each of the two alone left +7e-17
    and -1.3e-17 of the mass a step.
    """
    run_cfg = compose_case(CASE)
    solver = fresh_solver_for(CASE)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        start = math.fsum(fields.dists["ft"].flatten().tolist())
        final = solver(fields, pred_length=200, save_results=False)
        end = math.fsum(final.dists["ft"].flatten().tolist())

    assert abs(end / start - 1.0) < 1e-15


def test_the_equilibrium_of_the_population_has_the_isothermal_moments() -> None:
    """``sum f = rho``, ``sum c f = rho u`` and ``sum c c f = rho (theta I + u u)``: the
    second-order Hermite expansion of the Maxwellian at the lattice temperature."""
    solver = finite_volume_solver(solver_for(CASE))
    nodes = solver.lattice.velocities
    theta = float(solver.lattice.reference_temperature)
    dtype = solver.numeric.dtype
    rho = torch.full((1, 1, 2, 2), 1.3, dtype=dtype)
    u = torch.zeros(1, 2, 2, 2, dtype=dtype)
    u[:, 0], u[:, 1] = 0.07, -0.03
    temperature = torch.full_like(rho, theta)

    feq = solver.kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": temperature}
    )["ft"]

    momentum = torch.einsum("bq...,qd->bd...", feq, nodes)
    stress = torch.einsum("bq...,qa,qc->bac...", feq, nodes, nodes)
    velocity = u[0, :, 0, 0]
    torch.testing.assert_close(feq.sum(dim=1, keepdim=True), rho, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(momentum, rho * u, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(
        stress[0, :, :, 0, 0],
        1.3 * (theta * torch.eye(2, dtype=dtype) + torch.outer(velocity, velocity)),
        rtol=RTOL,
        atol=ATOL,
    )


def test_an_equilibrium_is_recomputed_where_the_velocity_moved() -> None:
    """The equilibrium depends on the velocity, so a velocity the cached population
    does not carry must not be served the cached population."""
    run_cfg = compose_case(CASE)
    solver = fresh_solver_for(CASE)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        solver.compute_equilibrium_populations(fields)
        cached = fields.dists["feq"].clone()
        fields.observables["velocity"] = 2.0 * fields.observables["velocity"]

        served = solver.kinetics.cell_equilibria_for_collide(fields)["ft"]

    theta = float(solver.lattice.reference_temperature)
    rho, u = fields.observables["density"], fields.observables["velocity"]
    along = torch.einsum("bd...,qd->bq...", u, solver.lattice.velocities) / theta
    speed_sq = (u * u).sum(dim=1, keepdim=True) / (2.0 * theta)
    expected = (
        rho
        * solver.lattice.static_weights.view(1, -1, 1, 1)
        * (1.0 + along + 0.5 * along * along - speed_sq)
    )
    torch.testing.assert_close(served, expected, rtol=RTOL, atol=ATOL)
    assert not torch.allclose(served, cached)


def test_the_closure_of_a_single_population_is_the_physics_own() -> None:
    """
    With no energy to recover a temperature from, the observables are the physics' closure of
    the density and momentum moments: ``u = j / rho`` and the isothermal temperature, at
    the full shape of the density.
    """
    solver = finite_volume_solver(solver_for(CASE))
    nodes = solver.lattice.velocities
    weights = solver.lattice.static_weights.view(1, -1, 1, 1)
    populations = (1.0 + 0.1 * torch.arange(1, 5).view(1, 1, 2, 2)) * weights
    velocities = nodes.view(1, *nodes.shape, 1, 1).expand(1, -1, -1, 2, 2)

    observables = solver.kinetics.observables_from_populations(
        {"ft": populations}, velocities
    )
    rho, u, temperature = (
        observables["density"],
        observables["velocity"],
        observables["temperature"],
    )

    torch.testing.assert_close(rho, populations.sum(dim=1, keepdim=True))
    torch.testing.assert_close(
        u,
        (populations.unsqueeze(2) * velocities).sum(dim=1) / rho,
        rtol=RTOL,
        atol=ATOL,
    )
    assert temperature.shape == rho.shape
    assert torch.all(temperature == solver.lattice.reference_temperature)


def test_an_energy_source_is_refused_where_no_population_carries_energy() -> None:
    solver = finite_volume_solver(solver_for(CASE))
    momentum = torch.zeros(1, 9, 2, 2)

    assert solver.kinetics.population_sources(momentum, None) == {"ft": momentum}
    assert solver.kinetics.population_sources(None, None) == {}
    with pytest.raises(ValueError, match="carry no energy"):
        solver.kinetics.population_sources(None, momentum)


def test_a_set_below_the_hermite_order_of_the_model_is_refused() -> None:
    """D2Q9 (order 3) steps the isothermal population and not the ideal gas's."""
    assert finite_volume_solver(solver_for(CASE)).lattice.hermite_order == 3
    with pytest.raises(ValueError, match="hermite_order=3; need >= 4"):
        fresh_solver_for(
            "testing/finite_volume_2d_uniform", "lattice@case.lattice=d2q9"
        )


def test_the_ghost_layer_equilibrium_a_step_rebuilds_is_given_the_velocity() -> None:
    """
    A ghost layer builds an equilibrium of its own from the observables at hand: it
    depends on the velocity, and a step that reaches one without it is refused rather
    than served rest.
    """
    overrides = ("boundary_conditions=open_2d",)
    run_cfg = compose_case(CASE, overrides)
    solver = fresh_solver_for(CASE, *overrides)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        final = solver(fields, pred_length=8, save_results=False)

    assert bool(torch.isfinite(final.dists["ft"]).all())
    assert float(final.observables["time"]) > 0.0
