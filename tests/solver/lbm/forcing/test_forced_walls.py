# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The body force of an MHD run between two walls: Hartmann flow.

The force acts on the momentum population ``F`` and the walls bounce back both ``F`` and
the magnetic population ``Gmag``. A uniform field ``B0`` across a channel driven by a force
``g`` along it, with insulating walls, has an exact steady state (Hartmann 1937). With the
half-width ``a``, ``k = B0 / sqrt(nu eta)`` and ``Ha = k a``, the velocity and the induced
field along the channel are

    u(y) = U (1 - cosh(k y) / cosh(Ha)),   U = g eta Ha / (B0^2 tanh(Ha)),
    b(y) = -(B0 / eta) U (y tanh(Ha) / Ha - sinh(k y) / (k cosh(Ha))).

The profiles solve the momentum balance ``nu u'' + B0 b' + g = 0`` and the induction
``eta b'' + B0 u' = 0``, with ``u = 0`` and ``b = 0`` on the walls (insulating).
"""

from __future__ import annotations

import math

import torch
from neurde.physics_schemes.mhd.physics import MHD
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for, rollout_from_observables

NX, NY, SOLID = 6, 20, 4
WIDTH = NY - SOLID
"""The fluid rows between the walls the solid rows leave when the box is periodic."""
STEPS = 3000
"""Several times the viscous time ``(WIDTH / pi)^2 / nu`` of the channel."""
FORCE = 1.5e-5
FIELD = 0.02
"""The applied field: a Hartmann number of 1.6 at the resistivity of the case."""
DT = torch.float64


def hartmann_flow() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The simulated and the exact profiles of the channel after ``STEPS`` steps.

    Returns:
        The simulated velocity and induced field along the channel, and the exact
        ones, each of shape ``(NY,)`` (rows of the solid slab included).
    """
    wall = (
        "{type: solid_wall, momentum: stationary_noslip, thermal: none, "
        f"magnetic: insulating, wall_field: [0.0, {FIELD}]}}"
    )
    solver = fresh_solver_for(
        "mhd/orszag_tang_vortex",
        f"case.discretization.spatial.grid=[{NX},{NY}]",
        "case.physics.parameters.reynolds=1.2",
        "++case.obstacles=[{kind: Box, enforcement: link_wall, "
        f"low: [0, 0], high: [{NX - 1}, {SOLID - 1}], wall: {wall}}}]",
        f"++case.physics.forcing_term={{type: constant, force: [{FORCE}, 0.0]}}",
    )
    physics = lbm_solver(solver).physics
    assert isinstance(physics, MHD)
    nu = float(physics.require_kinematic_viscosity_lattice())
    eta = float(physics.resistivity)

    fluid = (torch.arange(NY).view(1, 1, 1, NY) >= SOLID).expand(1, 1, NX, NY)
    applied = torch.zeros(1, 2, NX, NY, dtype=DT)
    applied[:, 1] = FIELD * fluid[:, 0]
    start = {
        "density": torch.ones(1, 1, NX, NY, dtype=DT),
        "velocity": torch.zeros(1, 2, NX, NY, dtype=DT),
        "magnetic_field": applied,
    }
    out = rollout_from_observables(
        solver,
        start,
        steps=STEPS,
        equilibrium_start=True,
        record_observables=["velocity", "magnetic_field"],
    )
    u = out["velocity"][0, 0, -1].mean(dim=0)
    b = out["magnetic_field"][0, 0, -1].mean(dim=0)

    half = WIDTH / 2
    y = torch.arange(NY, dtype=DT) - (SOLID - 0.5 + half)  # from the channel's middle
    k = FIELD / math.sqrt(nu * eta)
    ha = k * half
    core = FORCE * eta * ha / (FIELD**2 * math.tanh(ha))
    exact_u = core * (1 - torch.cosh(k * y) / math.cosh(ha))
    exact_b = (
        -(FIELD / eta)
        * core
        * (y * math.tanh(ha) / ha - torch.sinh(k * y) / (k * math.cosh(ha)))
    )
    return u, b, exact_u, exact_b


def test_a_forced_mhd_channel_between_insulating_walls_reaches_the_hartmann_profile() -> (
    None
):
    """
    The velocity is the exact profile to 1 % of its peak (0.4 % measured) and the
    induced field to 5 % of its peak (3.3 % measured).

    So the force and the magnetic population both work with a wall.
    """
    u, b, exact_u, exact_b = hartmann_flow()
    fluid = torch.arange(NY) >= SOLID

    peak_u = float(exact_u[fluid].max())
    peak_b = float(exact_b[fluid].abs().max())
    assert float((u - exact_u)[fluid].abs().max()) < 1e-2 * peak_u
    assert float((b - exact_b)[fluid].abs().max()) < 5e-2 * peak_b
    assert peak_b > 1e-4  # the field is induced: the test does not pass on b = 0
