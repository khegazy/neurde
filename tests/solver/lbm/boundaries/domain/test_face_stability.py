# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A pressure outlet closing an inlet-outlet channel at low viscosity, on the real solver.

The channel is open-closed to pressure waves (a velocity inlet and a prescribed-mass
outlet), so what a grid-scale disturbance does is decided by the faces. With the outlet's
non-equilibrium extrapolation alone and a relaxation time of ``0.5006`` a through-flow of
0.3 of the sound speed grows one at +0.01 .. +0.02 per step, from the seeded noise and
blowing the run up within a few thousand steps; the face node at ``tau >= 0.55`` stops it
(``docs/lattice-boltzmann/domain-boundaries.qmd``, "Pressure outlet"). The noise is tiny
and seeded, so the growth is the linear one.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from tests.support.solvers import fresh_solver_for, rollout_from_observables

NX = 24
NY = 4
STEPS = 500
EARLY = 50
VISCOSITY = 2e-4
"""Lattice kinematic viscosity: ``tau = 0.5006``."""
MACH = 0.3
SOUND_SPEED = math.sqrt(1.0 / 3.0)
THETA0 = 1.0 / 3.0


def _noise_at(tau_floor: float | None) -> tuple[float, float]:
    """The largest ``|rho - 1|`` of a through-flow channel early in the run and at its end."""
    floor = "" if tau_floor is None else f", tau_floor: {tau_floor}"
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{NX},{NY}]",
        f"case.discretization.temporal.grid={STEPS}",
        f"case.physics.parameters.reynolds={MACH * SOUND_SPEED * NX / VISCOSITY}",
        f"case.physics.parameters.mach={MACH}",
        "~case.boundary_conditions",
        "+case.boundary_conditions={Periodic: {axes: [y]}, x: {low: {type: inlet}, "
        f"high: {{type: pressure_outlet, mass: 1.0{floor}}}}}}}",
    )
    density = np.ones((1, 1, NX, NY)) + 1e-6 * np.random.default_rng(0).standard_normal(
        (1, 1, NX, NY)
    )
    velocity = torch.zeros(1, 2, NX, NY, dtype=torch.float64)
    velocity[:, 0] = MACH * SOUND_SPEED
    observables = {
        "density": torch.tensor(density, dtype=torch.float64),
        "velocity": velocity,
        "temperature": torch.full((1, 1, NX, NY), THETA0, dtype=torch.float64),
    }

    rho = rollout_from_observables(
        solver,
        observables,
        steps=STEPS,
        resume_simulation=True,
        equilibrium_start=True,
    )["density"][0, 0].numpy()

    noise = np.abs(rho - 1.0).reshape(rho.shape[0], -1).max(axis=1)
    return float(noise[EARLY]), float(noise[-1])


@pytest.mark.parametrize(
    ("tau_floor", "decays"),
    [
        pytest.param(None, True, id="default-floor"),
        pytest.param(0.5, False, id="no-floor"),
    ],
)
def test_the_face_node_floor_is_what_stops_the_channel_mode(
    tau_floor: float | None, decays: bool
) -> None:
    early, late = _noise_at(tau_floor)

    assert (late < early) is decays
