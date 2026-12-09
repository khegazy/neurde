# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The drag of a porous medium on the finite-volume step (``darcy_forchheimer``).

The law reads the state a case states (the superficial velocity) and gives the force on the
momentum density; the step carries the pore velocity, so the law's slope in the superficial
velocity is the one of the pore velocity times ``eps rho / rho~``
(:meth:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver.law_response`). A drag follows the velocity
stiffly (``implicit_stepping``): the step solves its half step through that slope, as the lattice
step does, so that a drag of the order of a step holds the flow at rest and does not reverse it.
The flows are the ones the lattice step is held to (``tests/solver/lbm/forcing``), each with
an answer that does not depend on either step:

* a uniform medium: ``dv/dt = -a v - b v^2 + eps G`` for the rates the law states, a closed form,
* Darcy's law through layers in series, ``v = G / (nu <1 / K>)``,
* the Brinkman equation along layers [@Guo2002b, Eq. 20],
  ``d_y(nu_e d_y v) - (eps nu / K) v + eps G = 0``, with the Bruggeman effective viscosity
  [@Bruggeman1935].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.forcing.laws.darcy_forchheimer import DarcyForchheimer
from tests.support.finite_volume_porous import (
    DTYPE,
    medium_run,
    rolled,
    state_of,
    steps_for,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.porous import (
    brinkman_profile,
    edge_porosity,
    permeability,
)


def drag(grain: float, force: float, *, forchheimer: bool = False) -> str:
    return (
        f"++case.physics.forcing_term={{type: darcy_forchheimer, grain_diameter: {grain}, "
        f"forchheimer: {str(forchheimer).lower()}, force: [{force}, 0.0]}}"
    )


@pytest.mark.parametrize(
    ("grain", "horizon"), [(8.0, 30.0), (0.2, 20.0)], ids=("transient", "stiff")
)
def test_a_linear_drag_in_a_uniform_medium_relaxes_at_its_rate(
    tmp_path: Path, grain: float, horizon: float
) -> None:
    """``v = (G K / nu)(1 - exp(-eps nu t / K))`` from rest, to ``1e-4``: the first at a
    third of its time, the second with a drag of five steps per step (``a dt = 5.2``), which
    the force applied at the state the step began from takes to ``1e8`` in a few steps."""
    eps, force = 0.5, 1e-4
    field = np.full((8, 8), eps)
    solver, run_cfg = medium_run(
        tmp_path,
        field,
        drag(grain, force),
        "++case.physics.parameters.reynolds=10",
        "++case.physics.parameters.mach=0.02",
        horizon=horizon,
    )
    solver = finite_volume_solver(solver)
    nu = float(solver.physics.require_kinematic_viscosity_lattice())

    time, record = rolled(solver, run_cfg, state_of(solver, field), steps_for(horizon))

    conductivity = float(permeability(np.array(eps), grain))
    rate = eps * nu / conductivity
    exact = force * conductivity / nu * (1.0 - np.exp(-rate * time))
    assert record["velocity"][0, 0].mean().item() == pytest.approx(exact, rel=1e-4)


def test_a_quadratic_drag_in_a_uniform_medium_decays_as_its_riccati_equation(
    tmp_path: Path,
) -> None:
    """``dv/dt = -a v - b v^2`` from ``v_0``, ``v = a v_0 e^{-a t} / (a + b v_0 (1 -
    e^{-a t}))``, to ``1e-3`` with ``b v_0 / a = 1.5`` (the linear drag alone is 29 % off)."""
    eps, grain, horizon, start = 0.5, 20.0, 60.0, 0.03
    field = np.full((8, 8), eps)
    solver, run_cfg = medium_run(
        tmp_path,
        field,
        drag(grain, 0.0, forchheimer=True),
        "++case.physics.parameters.reynolds=10",
        "++case.physics.parameters.mach=0.02",
        horizon=horizon,
    )
    solver = finite_volume_solver(solver)
    law = solver.forcing_term
    assert isinstance(law, DarcyForchheimer)
    linear, quadratic = (
        float(r)
        for r in law.drag_rates(
            torch.tensor(eps, dtype=DTYPE),
            solver.physics.require_kinematic_viscosity_lattice(),
        )
    )

    time, record = rolled(
        solver, run_cfg, state_of(solver, field, velocity=start), steps_for(horizon)
    )

    decay = np.exp(-linear * time)
    exact = linear * start * decay / (linear + quadratic * start * (1.0 - decay))
    assert quadratic * start / linear > 1.0
    assert record["velocity"][0, 0].mean().item() == pytest.approx(exact, rel=1e-3)


def test_a_drag_in_a_medium_keeps_the_flux_of_darcys_law_through_layers_in_series(
    tmp_path: Path,
) -> None:
    """From the flux of ``v = G / (nu <1 / K>)`` and the pressure it needs
    (``dp/dx = G - nu v / K``, the fluid's), the mean flux stays: Guo and Zhao's pressure
    would weigh the layers by ``eps``, 66 % more here, and the flux would leave it. The local
    velocity does not stay, to a ramp's discrete balance (the area term is not
    exact at a ramp), so the mean is what is held."""
    nx, ny, grain, force, horizon = 64, 4, 10.0, 1e-6, 300.0
    column = edge_porosity(nx, 3.0)
    field = np.ones((nx, ny)) * column[:, None]
    solver, run_cfg = medium_run(
        tmp_path,
        field,
        drag(grain, force),
        "++case.physics.parameters.mach=0.02",
        horizon=horizon,
    )
    solver = finite_volume_solver(solver)
    nu = float(solver.physics.require_kinematic_viscosity_lattice())
    conductivity = permeability(column, grain)
    darcy = force / (nu * np.mean(1 / conductivity))
    slope = force - nu * darcy / conductivity
    pressure = np.cumsum(slope) - 0.5 * slope
    pressure -= pressure.mean()
    state = state_of(
        solver, field, pressure=pressure[:, None] * np.ones((1, ny)), velocity=darcy
    )

    _, record = rolled(solver, run_cfg, state, steps_for(horizon))

    weighted = force * column.mean() / (nu * np.mean(column / conductivity))
    assert weighted / darcy > 1.6
    assert record["velocity"][0, 0].mean().item() == pytest.approx(darcy, rel=2e-3)


@pytest.mark.parametrize("exponent", [1.0, 0.5])
def test_a_drag_and_the_bruggeman_viscosity_keep_the_brinkman_profile_along_layers(
    exponent: float, tmp_path: Path
) -> None:
    """Flow along layers of porosity ``0.7 + 0.2 sin`` with a viscosity ``nu eps^-exponent``,
    started at the profile of ``d_y(nu_e d_y v) - (eps nu / K) v + eps G = 0``: it stays within
    ``3e-3`` (as the lattice step does), and the profile of ``nu_e d_yy v`` (2 to 5 % from it)
    is not a fixed point, which tests the viscous force, the effective viscosity and the drag
    together."""
    nx, ny, grain, force, horizon = 4, 64, 18.0, 1e-6, 250.0
    porosity = 0.7 + 0.2 * np.sin(2 * np.pi * (np.arange(ny) + 0.5) / ny)
    field = np.ones((nx, 1)) * porosity[None, :]
    overrides = [
        drag(grain, force),
        "++case.physics.parameters.reynolds=0.5",
        "++case.physics.parameters.mach=0.02",
        f"++case.subgrid.effective={{type: bruggeman, exponent: {exponent}}}",
    ]
    solver, run_cfg = medium_run(tmp_path, field, *overrides, horizon=horizon)
    solver = finite_volume_solver(solver)
    nu = float(solver.physics.require_kinematic_viscosity_lattice())
    profiles = {
        form: brinkman_profile(
            porosity,
            viscosity=nu,
            exponent=exponent,
            grain=grain,
            force=force,
            divergence_form=form,
        )
        for form in (True, False)
    }
    start = np.zeros((2, nx, ny))
    start[0] = profiles[True][None, :]

    _, record = rolled(
        solver, run_cfg, state_of(solver, field, velocity=start), steps_for(horizon)
    )

    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    profile = record["velocity"][0, 0].mean(dim=0).numpy()
    assert distance(profile, profiles[True]) < 3e-3
    assert distance(profile, profiles[False]) > 0.01


def test_a_drag_is_refused_a_centering_that_reads_the_force_at_a_predicted_state(
    tmp_path: Path,
) -> None:
    with pytest.raises(NotImplementedError, match="start of the step"):
        medium_run(
            tmp_path,
            np.full((8, 8), 0.5),
            "++case.physics.forcing_term={type: darcy_forchheimer, grain_diameter: 8, "
            "force_centering: midpoint}",
        )
