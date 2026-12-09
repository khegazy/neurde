# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic source terms are the moments that [@Xiao2025] derives them for.

[@Xiao2025, App. A, Eqs. A.18-A.20] gives the moments of the population source
``dOmega`` that recover [@Xiao2025, Eqs. 19-20], which the collision delivers ``1 - 1/2 tau`` of: the mass term has
zeroth moment ``q``, first moment ``q u`` and second moment ``(c_s^2 delta + u u) q``; a
momentum source ``F`` has first moment ``F`` and second ``u F + F u``.
The velocity ``u`` is nonzero here: those are the terms a mean flow switches on.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.physics_schemes.common.multipole import quadrupole_force
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.forcing.guo import guo_population_projection
from neurde.solver.lbm.forcing.multipole import (
    central_derivative,
    guo_monopole_projection,
)
from neurde.solver.lbm.solver import LBMSolver
from tests.support.solvers import solver_for

GRID = (6, 6)
RTOL = 1e-10
ATOL = 1e-12


@pytest.fixture(
    scope="module", params=[None, "[0.1,0.0]"], ids=["unshifted", "shifted"]
)
def solver(request: pytest.FixtureRequest) -> LBMSolver:
    """The lab-frame moments are the same on a shifted lattice, so one set of tests."""
    shifts = [] if request.param is None else [f"case.lattice.shifts={request.param}"]
    solver = kinetic_solver_of(solver_for("testing/minimal", *shifts))
    assert isinstance(solver, LBMSolver)
    return solver


@pytest.fixture(scope="module")
def state(solver: LBMSolver) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    dtype = solver.numeric.dtype
    velocity = 0.08 * torch.randn(1, 2, *GRID, generator=generator, dtype=dtype)
    temperature = torch.full(
        (1, 1, *GRID), solver.lattice.reference_temperature, dtype=dtype
    )
    return {
        "velocity": velocity,
        "temperature": temperature,
        "q": 1e-2 * torch.randn(1, 1, *GRID, generator=generator, dtype=dtype),
        "force": 1e-2 * torch.randn(1, 2, *GRID, generator=generator, dtype=dtype),
    }


def moments(
    solver: LBMSolver, source: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zeroth, first and second velocity moments of a ``(B, Q, *grid)`` source."""
    c = solver.lattice.velocities.to(source)
    zeroth = source.sum(dim=1, keepdim=True)
    first = torch.einsum("bq...,qd->bd...", source, c)
    second = torch.einsum("bq...,qd,qe->bde...", source, c, c)
    return zeroth, first, second


def test_the_mass_source_has_the_moments_of_eqs_19_and_20(
    solver: LBMSolver, state: dict[str, torch.Tensor]
) -> None:
    observables = {k: state[k] for k in ("velocity", "temperature")}
    u, q = state["velocity"], state["q"]
    cs2 = solver.lattice.reference_temperature

    zeroth, first, second = moments(
        solver, guo_monopole_projection(solver.lattice, observables, q)
    )

    torch.testing.assert_close(zeroth, q, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(first, q * u, rtol=RTOL, atol=ATOL)
    identity = torch.eye(2, dtype=u.dtype).view(1, 2, 2, 1, 1)
    expected = (cs2 * identity + u.unsqueeze(1) * u.unsqueeze(2)) * q.unsqueeze(1)
    torch.testing.assert_close(second, expected, rtol=RTOL, atol=ATOL)


def test_a_momentum_source_has_the_moments_of_eqs_19_and_20(
    solver: LBMSolver, state: dict[str, torch.Tensor]
) -> None:
    u, force = state["velocity"], state["force"]

    zeroth, first, second = moments(
        solver,
        guo_population_projection(lattice=solver.lattice, force=force, velocity=u),
    )

    torch.testing.assert_close(zeroth, torch.zeros_like(zeroth), rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(first, force, rtol=RTOL, atol=ATOL)
    expected = u.unsqueeze(2) * force.unsqueeze(1) + force.unsqueeze(2) * u.unsqueeze(1)
    torch.testing.assert_close(second, expected, rtol=RTOL, atol=ATOL)


def test_the_quadrupole_force_is_the_derivative_of_its_stress_field() -> None:
    """``G_i = d_i B_i + sum_{j != i} d_j b_i`` on a smooth periodic field."""
    n = 64
    k = 2 * math.pi / n
    x = torch.arange(n, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    b_src = torch.stack([torch.sin(k * xx), torch.sin(k * yy)]).unsqueeze(0)
    b_lat = torch.stack([torch.sin(k * yy), torch.sin(k * xx)]).unsqueeze(0)

    force = quadrupole_force(
        b_src, b_lat, derivative=central_derivative(frozenset({0, 1}))
    )

    expected = torch.stack(
        [
            k * torch.cos(k * xx) + k * torch.cos(k * yy),
            k * torch.cos(k * yy) + k * torch.cos(k * xx),
        ]
    ).unsqueeze(0)
    torch.testing.assert_close(force, expected, rtol=0.0, atol=2 * k**3)


def test_the_quadrupole_force_does_not_wrap_on_an_open_axis() -> None:
    """A ramp ``B_x = x`` has derivative 1 everywhere, edges included, on an open axis;
    a wrapping difference sees the far edge there (and the wrong sign of the jump)."""
    n = 16
    x = torch.arange(n, dtype=torch.float64)
    xx, _ = torch.meshgrid(x, x, indexing="ij")
    b_src = torch.stack([xx, torch.zeros_like(xx)]).unsqueeze(0)
    b_lat = torch.zeros_like(b_src)

    open_x = quadrupole_force(
        b_src, b_lat, derivative=central_derivative(frozenset({1}))
    )
    wrapped = quadrupole_force(
        b_src, b_lat, derivative=central_derivative(frozenset({0, 1}))
    )

    torch.testing.assert_close(open_x[:, 0], torch.ones_like(open_x[:, 0]))
    assert wrapped[0, 0, 0, 0] != 1.0
