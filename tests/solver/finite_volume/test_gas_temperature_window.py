# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The gas on the finite-volume step: the populations are held on the nodes of the
Gauss-Hermite set whatever the cell's velocity and temperature, and the equilibrium is
the Grad expansion of the Maxwellian of the cell's observables
(`neurde/equilibrium_closures/numeric/grad.py`).

The lattice's nodes have the variance of its reference temperature, one, so the gas is at home
where its temperature is near that: a Sod tube with a pressure of one on the left
(``T`` from 0.8 to 1) is solved well, and one whose gas is at a seventh of it is not (the
nodes are too far apart for so cold a Maxwellian). What is pinned is the tube against the
exact Riemann solution, on both transports, and the warning of a gas outside that window.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.initialization.state import initial_state
from neurde.logging import NeurdeProcessLog
from neurde.reference.riemann.euler_1d import exact_riemann
from neurde.simulation.rollout_results import forecast_on
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.base import BaseSolver

SEMI_LAGRANGIAN = [
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
]
TRANSPORTS = {"face_flux": [], "semi_lagrangian": SEMI_LAGRANGIAN}

CELLS = 100
STEPS = 60
LEFT, RIGHT = (1.0, 1.0), (0.125, 0.1)
"""The ``(density, pressure)`` of the two sides of the tube."""
GAMMA = 1.4


def sod_density_error(transport: str) -> float:
    """The mean error of the density of the tube after *STEPS* steps against the exact
    Riemann solution at the time reached, over the mean density."""
    run_cfg = compose_case(
        "sod/default",
        [
            f"case.discretization.spatial.grid=[{CELLS}]",
            *TRANSPORTS[transport],
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.seed_populations_from_observables(
            initial_state(
                solver,
                run_cfg,
                lambda x: {
                    "density": torch.where(x < 0.5, LEFT[0], RIGHT[0]),
                    "velocity": torch.zeros_like(x),
                    "pressure": torch.where(x < 0.5, LEFT[1], RIGHT[1]),
                },
            )
        )
        recorded = forecast_on(solver(fields, pred_length=STEPS, save_results=False))[1]
    x = (torch.arange(CELLS, dtype=torch.float64) + 0.5) / CELLS
    exact = exact_riemann(
        LEFT[0],
        0.0,
        LEFT[1],
        RIGHT[0],
        0.0,
        RIGHT[1],
        GAMMA,
        x,
        0.5,
        float(recorded["time"]),
    )
    assert exact is not None
    density = recorded["density"][0, 0].double()
    return float((density - exact["density"]).abs().mean() / exact["density"].mean())


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_sod_tube_matches_the_exact_riemann_solution(transport: str) -> None:
    """After a few tens of steps on a hundred cells the density is within 1 % of the
    exact solution on average."""
    assert sod_density_error(transport) < 1e-2


ROW = "fixed-gauge temperature"
HOT, COLD = (1.0, 0.1), (0.15, 0.015)
"""The ``(left, right)`` pressures of a tube whose gas is at the lattice's temperature
(``T`` 0.8 to 1.0, so well inside the window) and of the shipped ``sod/default``'s (``T``
0.12 to 0.15 of it, below)."""


def tube(pressures: tuple[float, float]) -> tuple[BaseSolver, Fields]:
    """The ``sod/default`` solver with the tube's pressures *pressures*, and the state it
    starts from."""
    run_cfg = compose_case("sod/default", [])
    solver = build_finite_volume(run_cfg)
    with solver_default_dtype(solver), torch.no_grad():
        fields = finite_volume_solver(solver).seed_populations_from_observables(
            initial_state(
                solver,
                run_cfg,
                lambda x: {
                    "density": torch.where(x < 0.5, LEFT[0], RIGHT[0]),
                    "velocity": torch.zeros_like(x),
                    "pressure": torch.where(x < 0.5, *pressures),
                },
            )
        )
    return solver, fields


def test_a_gas_on_the_lattice_nodes_far_from_its_temperature_is_warned_of() -> None:
    solver, fields = tube(COLD)

    (row,) = finite_volume_solver(solver).rollout_checks(fields)

    assert row.name == ROW
    assert row.status == "WARN"
    assert row.value is not None
    assert row.value == pytest.approx(0.015 / 0.125 / 1.0, rel=1e-6)


def test_a_gas_on_the_lattice_nodes_near_its_temperature_passes() -> None:
    solver, fields = tube(HOT)

    (row,) = finite_volume_solver(solver).rollout_checks(fields)

    assert row.status == "PASS"


def test_a_rollout_on_the_lattice_nodes_reports_the_temperature_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rollout reports the row with the other checks' warnings, once however many
    steps the gas stays outside the window."""
    solver, fields = tube(COLD)
    # the test solvers' logger is a silent one
    monkeypatch.setattr(solver, "logger", NeurdeProcessLog("neurde.test"))
    caplog.set_level(logging.WARNING)

    with solver_default_dtype(solver), torch.no_grad():
        solver(fields, pred_length=5, save_results=False)

    reported = [message for message in caplog.messages if ROW in message]
    assert len(reported) == 1
    assert "WARN" in reported[0]
