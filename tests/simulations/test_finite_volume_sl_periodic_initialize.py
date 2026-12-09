# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The acoustic wave of ``testing/finite_volume_sl_periodic``: one period across the box of the
case, travelling at the sound speed of the gas of the case."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, solver_default_dtype

CASE = "testing/finite_volume_sl_periodic"
CELLS = 128
AMPLITUDE = 1e-5


def painted_wave(length: float, gamma: float) -> dict[str, torch.Tensor]:
    """The observables that the case paints on a box of *length* for a gas of *gamma*."""
    run_cfg = compose_case(
        CASE,
        [
            f"++case.discretization.spatial.length=[{length}]",
            f"case.physics.parameters.specific_heat_ratio={gamma}",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    with solver_default_dtype(solver):
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields
    return {name: tensor[0, 0] for name, tensor in fields.observables.items()}


@pytest.mark.parametrize(
    ("length", "gamma"), [(1.0, 1.4), (2.5, 1.4), (1.0, 5.0 / 3.0), (4.0, 1.1)]
)
def test_the_wave_has_one_period_over_the_box_at_the_sound_speed_of_the_gas(
    length: float, gamma: float
) -> None:
    observables = painted_wave(length, gamma)
    density, velocity = observables["density"], observables["velocity"]
    pressure = observables["pressure"]
    phase = 2.0 * math.pi * (torch.arange(CELLS, dtype=density.dtype) + 0.5) / CELLS
    perturbation = density - 1.0
    torch.testing.assert_close(
        perturbation, AMPLITUDE * torch.sin(phase), rtol=1e-6, atol=1e-12
    )
    torch.testing.assert_close(
        velocity, math.sqrt(gamma) * perturbation, rtol=1e-6, atol=1e-12
    )
    torch.testing.assert_close(
        pressure, 1.0 + gamma * perturbation, rtol=1e-6, atol=1e-12
    )
