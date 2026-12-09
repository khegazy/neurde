# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where a rollout's tracks start: at the clock of the carrier it is handed.

A training or eval forward starts from a recorded sample, part-way through the run that
wrote it, so a track keyed on `accepted_step` has to be at that sample's step and not at
the first one.
"""

from __future__ import annotations

import math

import torch
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import (
    build_finite_volume,
    solver_default_dtype,
)

FORCED = "testing/finite_volume_2d_uniform"
"""A finite-volume box whose forcing rate a track of the accepted step drives."""

NX = 16
OMEGA = 0.3


def _mode_after_one_step(*, start: int, phase: float) -> torch.Tensor:
    """The velocity of a shear mode forced by ``r u``, one step from a carrier whose
    clock says *start*, with the rate ``r = 5 + 4.9 sin(0.3 step + phase)``."""
    run_cfg = compose_case(
        FORCED,
        [
            f"case.discretization.spatial.grid=[{NX},4]",
            f"case.discretization.spatial.length=[1.0,{4 / NX!r}]",
            "case.physics.parameters.dynamic_viscosity=1e-6",
            "+case.physics.forcing_term={type: linear, rate: 5.0}",
            "+case.runtime_control={tracks: {rate_ramp: {type: sine, time: accepted_step, "
            f"center: 5.0, amp: 4.9, omega: {OMEGA}, phase: {phase}}}}}, "
            "bindings: [{target: forcing.params.rate, track: rate_ramp}]}",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)
        centers = solver.context.grid.cell_centers(
            0, device=solver.numeric.device, dtype=solver.numeric.dtype
        )
        mode = torch.sin(2 * math.pi * centers).view(1, 1, NX, 1).expand(1, 1, NX, 4)
        velocity = torch.zeros(1, 2, NX, 4, dtype=torch.float64)
        velocity[:, 1:2] = 1e-4 * mode
        shape = (1, 1, NX, 4)
        fields = solver.seed_populations_from_observables(
            solver.initialize_from_primitives(
                {
                    "density": torch.ones(shape, dtype=torch.float64),
                    "velocity": velocity,
                    "temperature": torch.ones(shape, dtype=torch.float64),
                }
            )
        )
        fields.observables["time_index"] = start
        out = solver(fields, pred_length=1, save_results=False)
    return out.observables["velocity"][:, 1:2].clone()


def test_a_finite_volume_rollout_from_a_later_clock_drives_its_tracks_from_there() -> (
    None
):
    start = 40
    from_the_sample = _mode_after_one_step(start=start, phase=0.0)
    from_the_track_s_start = _mode_after_one_step(start=0, phase=OMEGA * start)
    from_zero = _mode_after_one_step(start=0, phase=0.0)

    assert not torch.allclose(from_zero, from_the_track_s_start, rtol=1e-9, atol=0)
    assert torch.allclose(from_the_sample, from_the_track_s_start, rtol=1e-12, atol=0)
