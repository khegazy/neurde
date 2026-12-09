# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The per-trial scratch between collide, advect and observables finalize (`StepScratch`)."""

from __future__ import annotations

import torch
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver, prepare_trial_dt
from tests.support.solvers import build_finite_volume

SMALL_SOD = "case.discretization.spatial.grid=[16]"


def test_a_trial_stages_collide_then_advect_then_finalize_and_leaves_no_advected_populations() -> (
    None
):
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)

    solver.collide(fields)
    scratch = solver.work.require_scratch()
    assert scratch.old_velocity is not None
    assert scratch.old_temperature is not None
    assert scratch.collided is not None

    solver.advect(fields)
    assert scratch.collided is None
    assert scratch.has_advected

    observables = solver.compute_observables(fields)
    assert {"density", "velocity", "temperature", "pressure"} <= set(observables)
    assert observables["pressure"].shape == observables["density"].shape
    assert not scratch.has_advected
    assert scratch.old_velocity is None
    assert scratch.old_temperature is None


def test_clearing_the_collide_stage_keeps_the_advected_populations_for_finalize() -> (
    None
):
    scratch = StepScratch()
    populations = {"ft": torch.zeros(4, 8), "gt": torch.zeros(4, 8)}
    scratch.collided = populations
    scratch.prepared = populations
    scratch.advected = populations

    scratch.clear_collide()

    assert scratch.collided is None
    assert scratch.prepared is None
    assert scratch.has_advected


def test_taking_the_advected_populations_empties_them() -> None:
    scratch = StepScratch()
    populations = {"ft": torch.ones(4, 8), "gt": torch.zeros(4, 8)}
    scratch.advected = populations

    taken = scratch.take_advected()

    assert taken is populations
    assert not scratch.has_advected
