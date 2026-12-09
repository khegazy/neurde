# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A driven linear rate on the LBM acts at the level control sets it for.

A Guo step puts the half force (``F / 2``) in the recovered velocity, and runtime control
sets what drives the law for the step that follows, after the step that has just run
recovered it. ``recenter_driven_forcing`` moves the half force to the new level; this is
the same rule as the finite-volume step's (`tests/solver/finite_volume/forcing/test_driven_forcing.py`).
"""

from __future__ import annotations

import math

import torch
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from tests.support.cases import compose_case
from tests.support.solvers import fresh_solver_for, solver_default_dtype

CASE = "testing/control_forcing_ramp"
STEPS = 60
CENTER, SWING, OMEGA = 0.05, 0.04, 0.0314159


def _amplitude_after_steps(swing: float) -> float:
    """The Taylor-Green mode's amplitude over its start, after ``STEPS`` steps."""
    overrides = (
        "++case.physics.parameters.mach=0.001",
        "++case.discretization.spatial.grid=[32,32]",
        f"++case.runtime_control.tracks.rate_ramp.center={CENTER}",
        f"++case.runtime_control.tracks.rate_ramp.amp={swing}",
        f"++case.runtime_control.tracks.rate_ramp.omega={OMEGA}",
    )
    run_cfg = compose_case(CASE, overrides)
    solver = fresh_solver_for(CASE, *overrides)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            kinetic_solver_of(solver), run_cfg, run_cfg.case.discretization
        )
        start = initial.fields.observables["velocity"].clone()
        _, variables = forecast_on(
            solver(
                initial.fields,
                pred_length=STEPS,
                save_results=False,
                record_forecast=True,
            )
        )
        end = variables["velocity"][:, :, -1]
    return float((end * start).sum() / (start * start).sum())


def test_a_driven_rate_is_applied_at_the_level_it_is_set_for() -> None:
    """
    A mode forced by ``r(t) u`` grows as ``exp(int r dt - nu k^2 t)``. The viscous factor
    comes from the run with the rate held at its centre, which grows as
    ``exp(center t)`` times it. With the half force at the old level the growth was 1.0%
    short, a delay of 0.55 steps; at the new level it is 0.2%, 0.1 steps.
    """
    held = _amplitude_after_steps(0.0) / math.exp(CENTER * STEPS)
    measured = math.log(_amplitude_after_steps(SWING) / held)
    quadrature = 4000
    exact = sum(
        CENTER + SWING * math.sin(OMEGA * (i + 0.5) * STEPS / quadrature)
        for i in range(quadrature)
    ) * (STEPS / quadrature)

    assert abs(measured / exact - 1.0) < 0.005
