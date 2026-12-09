# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`BaseSolver`'s seams: what the run half asks of a solver instead of inspecting it.

Real solvers of each family answer; a family with none of a thing says so by the
default.
"""

from __future__ import annotations

import h5py
import pytest
import torch
from neurde import build_solver
from neurde.io.rollout.backends.hdf5.geometry import read_geometry_history
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import single_process_config
from neurde.simulation.rollout_state import RolloutState
from neurde.solver.lbm.boundaries.modifiers.face_absorbing_sponge import (
    FaceAbsorbingSponge,
)
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.ibm import ibm_manager, quiescent_cylinder_solver
from tests.support.lbm import boundary_of, lbm_solver, sponge_solver
from tests.support.rollout_files import written_rollout
from tests.support.solvers import fresh_solver_for

LBM = ("testing/control_steady_stop", "case.discretization.spatial.grid=[8,6]")
CASE = "ibm/cylinder_expand"
FINITE_VOLUME = ("sod/default", "case.discretization.spatial.grid=[8]")


def test_an_lbm_solver_reports_its_closure_modules() -> None:
    solver = fresh_solver_for(*LBM)

    assert list(solver.statistics_owners()) == [
        "solver",
        "collision",
        "stabilizer",
        "equilibrium/F",
        "equilibrium/G",
    ]


def test_a_finite_volume_solver_owns_its_statistics_and_the_maps_of_its_faces() -> None:
    solver = fresh_solver_for(*FINITE_VOLUME)

    assert list(solver.statistics_owners()) == [
        "solver",
        "limited_faces",
    ]


def test_a_surrogates_file_describes_no_lattice_physics_or_obstacles_though_it_binds_them() -> (
    None
):
    run_cfg = compose_case(
        "testing/minimal_compressible",
        ["task=train_surrogate", "solver=surrogate", "surrogate=fno"],
    )
    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=torch.device("cpu")),
        logger=NeurdeProcessLog.null("tests.solver.host"),
        discretization=run_cfg.case.discretization,
    )

    geometry = solver.recording_geometry()

    assert not geometry.solid.any() and not geometry.blanked.any()
    assert not geometry.overlays
    assert solver.lattice is not None and solver.physics is not None
    attributes = solver.file_attributes(None)
    assert "lattice" not in attributes
    assert "pressure_convention" not in attributes
    assert solver.file_obstacles() is None
    assert solver.stateful_components() == {}
    assert solver.statistics_owners() == {"solver": solver}


def test_an_lbm_recording_geometry_draws_each_domain_face_and_skips_the_sponge() -> (
    None
):
    """A sponge is a buffer, not a face: it owns none and is not drawn."""
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=(8, 4))
    assert boundary_of(solver, FaceAbsorbingSponge) is not None

    geometry = solver.recording_geometry()

    assert [layer.kind for layer in geometry.overlays] == ["surface"]
    assert tuple(geometry.solid.shape) == (8, 4)


def test_a_wrapper_with_a_sponge_names_an_unconfigured_face_when_asked_to_drive_it() -> (
    None
):
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=(8, 4))
    wrapper = present(lbm_solver(solver).boundary_conditions)

    with pytest.raises(KeyError, match="no boundary condition is configured"):
        wrapper.set_driven("y", "low", "density", 1.0)


def test_a_finite_volume_recording_geometry_has_the_immersed_obstacle() -> None:
    solver = quiescent_cylinder_solver(24, interior="blanked", thermal="t_passive")

    geometry = finite_volume_solver(solver).recording_geometry()

    assert geometry.solid.any() and geometry.blanked.any()


def test_a_remask_tells_the_recorder_of_the_open_rollout() -> None:
    """An obstacle rebuilding its markers makes the recorded geometry stale."""
    solver = quiescent_cylinder_solver(24, interior="blanked", thermal="t_passive")
    solver.rollout_state = RolloutState.open(solver)
    manager = ibm_manager(solver)
    assert not solver.recorder.geometry_changed

    manager.rebuild_markers(manager.obstacles[0])

    assert solver.recorder.geometry_changed


def test_the_geometry_on_disk_follows_a_growing_obstacle(tmp_path) -> None:
    """A continuum-IBM cylinder whose radius is driven records the geometry it started
    with and, for each frame, the one that frame was computed with."""
    overrides = (
        "case.runtime_control.tracks.obstacle_radius.t1=8",
        "case.runtime_control.tracks.obstacle_radius.y1=14.0",
    )
    initial = fresh_solver_for(CASE, *overrides).recording_geometry()

    path = written_rollout(CASE, *overrides, tmp_path=tmp_path, steps=4)

    with h5py.File(path, "r") as handle:
        history = read_geometry_history(handle)
        sizes = [int(history.at(slot).solid.sum()) for slot in range(4)]
        assert int(history.base.solid.sum()) == int(initial.solid.sum())
    assert sizes == sorted(sizes)
    assert sizes[-1] > sizes[0] > initial.solid.sum()
