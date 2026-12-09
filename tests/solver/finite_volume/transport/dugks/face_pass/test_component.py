# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The face pass as a member of the solver
(`neurde/solver/finite_volume/transport/dugks/face_pass/component.py`):

what it is built from and the fluxes it returns.
"""

from __future__ import annotations

import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.reconstruction.schemes import Reconstruction
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.transport.dugks.face_pass import (
    FacePass,
    FacePassFluxResult,
)
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    face_pass_of,
    face_stencil,
    finite_volume_solver,
    invoke_step,
    prepare_trial_dt,
)
from tests.support.solvers import fresh_solver_for

SOD = "sod/default"
GRID = "case.discretization.spatial.grid=[32]"


def collided_sod(*overrides: str) -> tuple[FiniteVolumeSolver, Fields]:
    """A Sod solver and its initial fields after the collide of a trial: the
    bar-plus populations the face pass reads are on the step scratch."""
    run_cfg = compose_case(SOD, [GRID, *overrides])
    solver = fresh_solver_for(SOD, GRID, *overrides)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)
    solver.collide(fields)
    return solver, fields


def x_fluxes(solver: FiniteVolumeSolver, fields: Fields) -> FacePassFluxResult:
    """The x face pass of the collided trial, as the solver's advect calls it."""
    scratch = solver.work.require_scratch()
    assert scratch.prepared is not None
    return face_pass_of(solver).fluxes(
        0,
        scratch.prepared,
        fields,
        boundary=solver.boundary,
        force=solver.staged_force(),
        flags=face_pass_of(solver).donor_flags(fields, solver.boundary),
    )


def test_the_face_pass_is_built_once_from_the_solvers_members() -> None:
    """The solver builds the one face pass with its own kinetics, frames, collision,
    mesh, reconstruction, options and step work, and the pass holds no
    solver; a trial neither rebuilds nor replaces it."""
    solver = fresh_solver_for(SOD, GRID)
    solver = finite_volume_solver(solver)
    face_pass = face_pass_of(solver)

    assert isinstance(face_pass, FacePass)
    assert face_pass.numeric is solver.numeric
    assert face_pass.kinetics is solver.kinetics
    assert face_pass.frames is solver.frames
    assert face_pass.collision is solver.collision
    assert face_pass.run_context is solver.context
    assert isinstance(face_pass.reconstruction, Reconstruction)
    assert face_pass.config is solver.config.transport
    assert face_pass.work is solver.work
    assert not any(value is solver for value in vars(face_pass).values())

    invoke_step(solver, initial_fields(compose_case(SOD, [GRID]), solver))
    assert face_pass_of(solver) is face_pass


def test_the_face_pass_fluxes_of_sod_are_the_same_to_both_sides_of_each_face() -> None:
    """The pass returns a `FacePassFluxResult` whose mass and normal-momentum fluxes,
    taken on each side's own velocity nodes, are the same number on the low and the high
    side of every face: what leaves one cell enters the other."""
    solver, fields = collided_sod()
    result = x_fluxes(solver, fields)
    assert isinstance(result, FacePassFluxResult)
    scratch = solver.work.require_scratch()
    assert scratch.prepared is not None
    stencil = face_stencil(solver, 0, fields, bar_plus=scratch.prepared)
    label = solver.kinetics.populations.labels[0]
    nodes = {
        side: solver.kinetics.population_velocities(
            cell.observables["velocity"], cell.observables["temperature"]
        )[label][:, :, 0]
        for side, cell in (("low", stencil.left.cell), ("high", stencil.right.cell))
    }

    assert result.flux0[label].shape == result.flux1[label].shape
    for moment in (0, 1):
        low = (nodes["low"] ** moment * result.flux0[label]).sum(dim=1)
        high = (nodes["high"] ** moment * result.flux1[label]).sum(dim=1)
        torch.testing.assert_close(low, high, rtol=1e-9, atol=1e-12)
        assert low.abs().max() > 0.0
