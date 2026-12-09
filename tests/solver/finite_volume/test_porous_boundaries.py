# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The domain faces of a porous medium on the finite-volume step.

The ghost cell of a face is made of the carrier's own variables, the pore ones: an outflow
copies the adjacent cell and a reflective face flips its normal velocity, whatever the
porosity; a face that states a state (``fixed_state``, an inlet, a strip, a split) states it in
the superficial variables a case states its state in, and its ghost is that state's pore
variables at the porosity of the adjacent cell.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.solver.finite_volume.boundaries.ghost_states import (
    fixed_state,
    fixed_velocity,
)
from tests.support.finite_volume_porous import (
    DTYPE,
    medium_run,
    rolled,
    state_of,
    steps_for,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.porous import permeability

NX, NY = 24, 8
EPS = 0.5


def walls_in_x(*faces: str) -> tuple[str, ...]:
    low, high = faces
    return (
        "~case.boundary_conditions",
        f"++case.boundary_conditions={{x: {{low: {low}, high: {high}}}, "
        "Periodic: {axes: [y]}}",
    )


def test_a_fixed_state_ghost_carries_the_pore_variables_of_the_state_it_states(
    tmp_path: Path,
) -> None:
    """``(rho, u)`` stated is ``(rho - (1 - eps) rho_0, u / eps)`` at the porosity of the
    adjacent cell, whatever it is there; a clear fluid's ghost is the state itself."""
    field = np.full((NX, NY), EPS)
    solver, _ = medium_run(tmp_path, field)
    kinetics = finite_volume_solver(solver).kinetics
    eps = torch.linspace(0.4, 0.9, NY, dtype=DTYPE).reshape(1, 1, NY)
    adjacent = {
        "density": torch.ones(1, 1, NY, dtype=DTYPE),
        "velocity": torch.zeros(1, 2, NY, dtype=DTYPE),
        "temperature": torch.full((1, 1, NY), 0.3, dtype=DTYPE),
    }

    rho, u, _ = fixed_state(
        {**adjacent, "porosity": eps}, [1.02, 0.03, 0.0, 0.0], kinetics=kinetics
    )
    clear_rho, clear_u, _ = fixed_state(
        adjacent, [1.02, 0.03, 0.0, 0.0], kinetics=kinetics
    )

    torch.testing.assert_close(rho, 1.02 - (1.0 - eps))
    torch.testing.assert_close(u[:, 0], 0.03 / eps[:, 0])
    torch.testing.assert_close(clear_rho, torch.full_like(clear_rho, 1.02))
    torch.testing.assert_close(clear_u[:, 0], torch.full_like(clear_u[:, 0], 0.03))


def test_a_fixed_velocity_ghost_carries_the_darcy_flux_at_the_porosity_beside_it(
    tmp_path: Path,
) -> None:
    """The stated velocity is the superficial one: the ghost's pore velocity is ``u /
    eps`` at the porosity of the adjacent cell, and its mass and temperature are that
    cell's, whatever the density the case's reference has."""
    field = np.full((NX, NY), EPS)
    solver, _ = medium_run(tmp_path, field)
    kinetics = finite_volume_solver(solver).kinetics
    eps = torch.linspace(0.4, 0.9, NY, dtype=DTYPE).reshape(1, 1, NY)
    adjacent = {
        "density": 0.3 + torch.rand(1, 1, NY, dtype=DTYPE),
        "velocity": torch.rand(1, 2, NY, dtype=DTYPE),
        "temperature": torch.full((1, 1, NY), 0.3, dtype=DTYPE),
    }

    rho, u, temperature = fixed_velocity(
        {**adjacent, "porosity": eps}, [0.03, 0.0], kinetics=kinetics
    )
    clear_rho, clear_u, _ = fixed_velocity(adjacent, [0.03, 0.0], kinetics=kinetics)

    torch.testing.assert_close(rho, adjacent["density"])
    torch.testing.assert_close(temperature, adjacent["temperature"])
    torch.testing.assert_close(u[:, 0], 0.03 / eps[:, 0])
    torch.testing.assert_close(u[:, 1], torch.zeros_like(u[:, 1]))
    torch.testing.assert_close(clear_rho, adjacent["density"])
    torch.testing.assert_close(clear_u[:, 0], torch.full_like(clear_u[:, 0], 0.03))


@pytest.mark.parametrize(
    "faces",
    [
        ("{type: fixed_state, state: [1.0, 0.0, 0.0, 0.0]}",) * 2,
        ("{type: neuman}", "{type: neuman}"),
        ("{type: reflective}", "{type: reflective}"),
    ],
    ids=("fixed state", "outflow", "reflective"),
)
def test_a_fluid_at_rest_stays_at_rest_between_any_two_faces_of_a_medium(
    tmp_path: Path, faces: tuple[str, str]
) -> None:
    """A uniform medium at the reference density and no velocity: a ghost that is not the
    carrier's own variables (the stated state of a face left in the superficial ones) is a
    wall of the wrong density and starts a flow at once."""
    field = np.full((NX, NY), EPS)
    horizon = 20.0
    solver, run_cfg = medium_run(tmp_path, field, *walls_in_x(*faces), horizon=horizon)
    state = state_of(finite_volume_solver(solver), field)

    _, record = rolled(solver, run_cfg, state, steps_for(horizon))

    assert record["velocity"].abs().max() < 1e-10
    torch.testing.assert_close(record["density"], state["density"])


def test_an_outflow_lets_a_pulse_of_a_medium_leave_as_it_does_a_clear_fluid(
    tmp_path: Path,
) -> None:
    """A Gaussian of fluid pressure in a uniform medium travels at the sound speed to the
    open ends and leaves: after three crossing times what is left is a few per cent of
    the pulse, the same as in a clear fluid: the pore velocity is the clear fluid's at a uniform
    porosity, so the superficial one that is left is ``eps`` times it."""
    horizon = 70.0
    left = {}
    for label, porosity in (("clear", 1.0), ("medium", EPS)):
        field = np.full((NX * 2, NY), porosity)
        directory = tmp_path / label
        directory.mkdir()
        solver, run_cfg = medium_run(
            directory,
            field,
            *walls_in_x("{type: neuman}", "{type: neuman}"),
            horizon=horizon,
        )
        x = (np.arange(NX * 2) + 0.5)[:, None] * np.ones((1, NY))
        pulse = 1e-4 * np.exp(-(((x - NX) / 3.0) ** 2))
        state = state_of(finite_volume_solver(solver), field, pressure=pulse)

        _, record = rolled(solver, run_cfg, state, steps_for(horizon))

        left[label] = float(record["velocity"].abs().max())

    assert left["clear"] < 0.1 * 1e-4 / 0.577
    assert left["medium"] / EPS == pytest.approx(left["clear"], rel=0.05)


@pytest.mark.parametrize(
    "faces",
    [
        ("{type: fixed_state, state: [1.0, 0.0, 0.0, 0.0]}",) * 2,
        ("{type: neuman}", "{type: neuman}"),
        ("{type: reflective}", "{type: reflective}"),
        ("{type: inlet, mass: free, velocity: 0.0}", "{type: neuman}"),
    ],
    ids=("fixed state", "outflow", "reflective", "free-mass inlet"),
)
def test_a_fluid_at_a_uniform_pressure_stays_at_rest_in_a_medium_that_varies_to_the_faces(
    tmp_path: Path, faces: tuple[str, str]
) -> None:
    """The pressure the walls of the pores take is in the face flux, so the faces of the
    domain are as balanced as the cells between them: an area term of the cells alone, a
    one-sided difference at the first and the last of them, leaves 1e-2 of speed here
    and an outflow ``0.2`` of it."""
    x = np.arange(NX)
    column = 0.7 + 0.2 * np.sin(2 * np.pi * (x + 0.5) / NX)
    field = np.ones((NX, NY)) * column[:, None]
    horizon = 30.0
    solver, run_cfg = medium_run(tmp_path, field, *walls_in_x(*faces), horizon=horizon)
    state = state_of(finite_volume_solver(solver), field)

    _, record = rolled(solver, run_cfg, state, steps_for(horizon))

    assert record["velocity"].abs().max() < 1e-12
    torch.testing.assert_close(record["density"], state["density"])


def test_a_darcy_flux_stated_at_the_inlet_is_the_flux_through_the_medium(
    tmp_path: Path,
) -> None:
    """An inlet of ``mass: free`` states the superficial velocity ``U`` and takes the
    mass of the cell beside it: the flux through a uniform medium is ``U`` at every cell
    (the mass is conserved, whatever the pressure the drag builds), and the pressure
    gradient is Darcy's, ``-nu U / K`` of the permeability of the medium."""
    nx, flux, grain, horizon = 16, 0.005, 100.0, 300.0
    field = np.full((nx, NY), EPS)
    solver, run_cfg = medium_run(
        tmp_path,
        field,
        "++case.physics.forcing_term={type: darcy_forchheimer, "
        f"grain_diameter: {grain}, forchheimer: false, force: [0.0, 0.0]}}",
        "++case.physics.parameters.mach=0.02",
        "++case.physics.parameters.reynolds=10",
        *walls_in_x(f"{{type: inlet, mass: free, velocity: {flux}}}", "{type: neuman}"),
        horizon=horizon,
    )
    solver = finite_volume_solver(solver)
    viscosity = float(solver.physics.require_kinematic_viscosity_lattice())
    state = state_of(solver, field, velocity=flux)

    _, record = rolled(solver, run_cfg, state, steps_for(horizon))

    velocity = record["velocity"][0, 0].numpy().mean(axis=1)
    pressure = record["pressure"][0, 0].numpy().mean(axis=1)
    np.testing.assert_allclose(velocity / flux, 1.0, atol=1e-2)
    cells = np.arange(nx)[2:-2]
    gradient = np.polyfit(cells, pressure[2:-2], 1)[0]
    darcy = -viscosity * flux / permeability(np.array(EPS), grain)
    assert gradient / darcy == pytest.approx(1.0, abs=3e-2)
