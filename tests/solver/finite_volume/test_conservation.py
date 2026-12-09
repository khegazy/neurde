# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Conservation of mass and energy by the compressible finite-volume step, on a periodic box.

On a periodic box nothing leaves: the face fluxes telescope, so what is left to move the
totals is what a step does to each cell, the collision and the change of frame, and that
is exact when the lattice's quadrature is (`tests/lattice/test_quadrature.py`).
The weights rounded one at a time were not: their second moment, ``5e-16`` off
``theta``, made the equilibrium of a cell's observables hold ``9e-17`` more energy than the
cell, which every collision pulled toward, a systematic ``+3e-16`` of the energy a step.

The totals are summed in rational arithmetic: a float sum of 1024 cells has the
resolution of the drift being measured.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.state import initial_state
from tests.support.cases import compose_case
from tests.support.solvers import fresh_solver_for

CASE = "testing/finite_volume_2d_uniform"
BOX = (
    "++case.discretization.spatial.grid=[32,32]",
    "++case.discretization.spatial.resolution=0.03125",
)
GAMMA = 1.4
STEPS = 100
SCHEMES = [
    pytest.param((), id="first-order"),
    pytest.param(
        (
            "case.solver.transport.reconstruction.muscl=true",
            "++case.solver.transport.reconstruction.scheme=teno5",
        ),
        id="teno5",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        (
            "case.solver.transport.reconstruction.muscl=true",
            "++case.solver.transport.reconstruction.scheme=mp5",
        ),
        id="mp5",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        (
            "case.solver.transport.reconstruction.muscl=true",
            "++case.solver.transport.reconstruction.scheme=teno6thinc",
        ),
        id="teno6thinc",
        marks=pytest.mark.slow,
    ),
]
"""The fixture steps the faces at first order; the high-order reconstructions read two
(or five, with a tanh step) cells past each side of a face along every axis, and the
flux is a flux whichever profile it integrates."""


def smooth_box(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Density, both velocities and pressure of one wave in each direction."""
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    phase = 2 * math.pi
    return {
        "density": 1.0 + 0.2 * torch.sin(phase * xx) * torch.sin(phase * yy),
        "velocity": torch.stack(
            (0.3 * torch.sin(phase * yy), 0.2 * torch.cos(phase * xx)), dim=-1
        ),
        "pressure": 1.0 + 0.1 * torch.cos(phase * (xx + yy)),
    }


def totals(fields: Fields) -> tuple[Fraction, Fraction]:
    """Exact mass and total energy ``rho (|u|^2 / 2 + T / (gamma - 1))`` of the box."""
    density = fields.observables["density"]
    velocity = fields.observables["velocity"]
    temperature = fields.observables["temperature"]
    energy = density * (
        0.5 * (velocity * velocity).sum(dim=1, keepdim=True)
        + temperature / (GAMMA - 1.0)
    )
    return (
        sum((Fraction(x) for x in density.flatten().tolist()), Fraction(0)),
        sum((Fraction(x) for x in energy.flatten().tolist()), Fraction(0)),
    )


@pytest.mark.slow
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_energy_and_mass_of_a_periodic_box_drift_by_no_more_than_roundoff(
    scheme: tuple[str, ...],
) -> None:
    """
    100 steps of a smooth 32 x 32 box: mass to ``1e-15`` (it held ``1e-14`` with the
    weights' sum off by an ulp) and energy to ``1.5e-14`` (``6.7e-15`` measured; ``3.4e-14``
    with the second moment ``1e-16`` off and ``6e-14`` with it ``5e-16`` off).
    """
    run_cfg = compose_case(CASE, [*BOX, *scheme])
    solver = fresh_solver_for(CASE, *BOX, *scheme)
    with torch.no_grad():
        fields = initial_state(solver, run_cfg, smooth_box)
        mass, energy = totals(fields)
        final = solver(fields, pred_length=STEPS, save_results=False)
        mass_after, energy_after = totals(final)

    assert abs(float(mass_after / mass - 1)) < 1e-15
    assert abs(float(energy_after / energy - 1)) < 1.5e-14


def test_a_finite_volume_run_that_states_a_conservation_block_is_monitored() -> None:
    """The rollout every kinetic family shares attaches the monitor the case asks for: a
    periodic box holds its mass to rounding, and the run says by how much."""
    overrides = (*BOX, "+conservation_monitor@case.conservation_monitor=closed")
    run_cfg = compose_case(CASE, list(overrides))
    solver = fresh_solver_for(CASE, *overrides)
    with torch.no_grad():
        fields = initial_state(solver, run_cfg, smooth_box)
        solver(fields, pred_length=5, save_results=False)

    drift = solver.rollout_stats.mass_rel_drift
    assert drift is not None
    assert abs(drift) < 1e-12


def test_a_finite_volume_run_that_states_no_conservation_block_is_not_monitored() -> (
    None
):
    run_cfg = compose_case(CASE, list(BOX))
    solver = fresh_solver_for(CASE, *BOX)
    with torch.no_grad():
        fields = initial_state(solver, run_cfg, smooth_box)
        solver(fields, pred_length=2, save_results=False)

    assert solver.rollout_stats.mass_rel_drift is None
