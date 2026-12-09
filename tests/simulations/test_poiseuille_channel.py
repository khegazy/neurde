# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``poiseuille/channel``: a gas driven by a body force between two ``wall`` domain faces
reaches the exact parabola ``u = g / (2 nu) (y - y_a) (y_b - y)`` with its zero half a cell
outside the first and last row (halfway bounce-back).
"""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.common.viscous import ViscousPhysics
from simulations.poiseuille.analytic import peak_velocity, profile
from tests.support.cases import compose_case
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver, rollout_from_case_initialize

FORCE = 3.0e-5
STEPS = 4500
LOW, HIGH = -0.5, 15.5
"""The walls: half a cell outside the first and last of the 16 rows."""


def test_a_forced_gas_between_two_wall_faces_reaches_the_parabola() -> None:
    """The steady profile is the parabola to 0.5 % of its peak (second order: 1.4 % at 8
    rows, 0.35 % at 16, 0.10 % at 32), the flow is mass-conserving, and there is no
    crossflow."""
    run_cfg = compose_case("poiseuille/channel", [])
    solver, discretization = build_solver(run_cfg)
    physics = lbm_solver(solver).physics
    assert isinstance(physics, ViscousPhysics)
    nu = float(physics.require_kinematic_viscosity_lattice())
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=STEPS
    )
    velocity = observables["velocity"][0, :, -1]  # (D, nx, ny)
    u = velocity[0].mean(dim=0)

    y = torch.arange(u.shape[0], dtype=u.dtype)
    exact = profile(y, force=FORCE, nu=nu, low=LOW, high=HIGH)
    peak = peak_velocity(force=FORCE, nu=nu, low=LOW, high=HIGH)

    assert float((u - exact).abs().max()) < 5e-3 * peak
    assert float(velocity[1].abs().max()) < 1e-12
    assert float(observables["density"][0, 0, -1].sum()) == pytest.approx(
        8 * 16, rel=1e-9
    )


MACH, REYNOLDS = 0.05, 50
NX, NY, INFLOW_STEPS = 64, 16, 8000


def inflow_channel(mass: str) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """The velocity ``(nx, ny)`` and density of a channel with a uniform inlet of *mass*
    mode, a pressure outlet and two wall faces, the viscosity, and the mass flux
    (density times velocity, averaged across the gap) of each column."""
    run_cfg = compose_case(
        "poiseuille/channel",
        [
            f"case.discretization.spatial.grid=[{NX},{NY}]",
            f"case.discretization.temporal.grid={INFLOW_STEPS}",
            f"case.physics.parameters.mach={MACH}",
            f"case.physics.parameters.reynolds={REYNOLDS}",
            "~case.physics.forcing_term",
            "~case.boundary_conditions",
            f"++case.boundary_conditions={{x: {{low: {{type: inlet, mass: {mass}}}, "
            "high: {type: pressure_outlet, mass: 1.0}}, "
            "y: {low: {type: wall}, high: {type: wall}}}",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    physics = lbm_solver(solver).physics
    assert isinstance(physics, ViscousPhysics)
    nu = float(physics.require_kinematic_viscosity_lattice())
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=INFLOW_STEPS
    )
    return (
        observables["velocity"][0, 0, -1],
        observables["density"][0, 0, -1],
        nu,
        MACH / 3**0.5,
    )


@pytest.mark.slow
def test_a_free_mass_inlet_delivers_its_flux_and_the_channel_develops_to_poiseuille() -> (
    None
):
    """Uniform inflow, a pressure outlet and two walls: the flux through every column is
    the prescribed one (to the two wall-row nodes of the inlet), the profile downstream
    is the parabola (centre / mean = 3/2) and the pressure falls as ``-12 nu U /
    H^2``."""
    u, rho, nu, speed = inflow_channel("free")

    flux = (rho * u).mean(dim=1)
    assert float(flux.min()) / float(flux.max()) > 1 - 1e-3
    assert float(flux.mean()) == pytest.approx(speed, rel=0.04)

    developed = slice(NX // 2, NX - 8)
    ratio = u[developed, NY // 2] / u[developed].mean(dim=1)
    assert float(ratio.mean()) == pytest.approx(1.5, rel=0.01)
    pressure = (rho - 1.0) / 3.0
    slope = float(
        (pressure[developed.stop].mean() - pressure[developed.start].mean())
        / (developed.stop - developed.start)
    )
    assert slope == pytest.approx(
        -12.0 * nu * float(u[developed].mean()) / NY**2, rel=0.03
    )


@pytest.mark.slow
def test_a_fixed_mass_inlet_carries_less_than_its_flux_in_a_pressure_driven_channel() -> (
    None
):
    """Why the option exists: pinning the density and the velocity over-specifies a
    subsonic face, and the channel passes 14 % less than the stated flux here (the shortfall grows with
    the pressure drop the face has to carry: 24 % at 96 by 16 cells)."""
    u, rho, _, speed = inflow_channel("fixed")

    assert float((rho * u).mean(dim=1)[NX // 2]) < 0.9 * speed
