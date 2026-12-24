# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Recording geometry of a solver (`BaseSolver.recording_geometry`,
`neurde/ibm/recording.py` and `assemble_recording_geometry`)."""

from __future__ import annotations

import h5py
import numpy as np
import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.initialization.loader import run_initialize
from neurde.io.rollout.backends.hdf5.geometry import (
    read_recording_geometry,
    write_recording_geometry,
)
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.fields import uniform_fields
from tests.support.finite_volume_solver import ensure_trial_clock, finite_volume_solver
from tests.support.ibm import ibm_manager, quiescent_cylinder_solver
from tests.support.solvers import build_finite_volume


def test_blanked_cells_are_conveyed_by_geometry_masks_not_a_nan_payload(
    tmp_path,
) -> None:
    """Disk observables stay finite; blanked cells are conveyed by geometry masks."""
    solver = quiescent_cylinder_solver(24, interior="blanked", thermal="t_passive")
    solver = finite_volume_solver(solver)
    (obstacle,) = ibm_manager(solver).obstacles
    obstacle.wall_velocity = torch.zeros(2, dtype=torch.float64)
    fields = uniform_fields(solver)
    ensure_trial_clock(solver, fields)
    with torch.no_grad():
        result = solver.step(fields)
        fields = result.fields
        assert result.accepted

    payload = fields.for_recording()
    m = present(obstacle.fixed_region).mask
    density = narrow(payload.observables["density"], torch.Tensor)
    assert torch.isfinite(density[0, 0][m]).all()
    torch.testing.assert_close(
        density[0, 0][m],
        torch.ones(int(m.sum()), dtype=solver.numeric.dtype),
    )

    geom = solver.recording_geometry()
    assert geom.blanked.shape == solver.context.grid.counts
    assert bool(geom.blanked.any())
    assert bool(geom.solid.any())
    assert not np.any(geom.blanked.astype(bool) & ~geom.solid.astype(bool))
    assert np.array_equal(geom.fluid.astype(bool), ~geom.solid.astype(bool))
    assert any(layer.kind == "interior" for layer in geom.overlays)

    path = tmp_path / "geom.h5"
    with h5py.File(path, "w") as handle:
        write_recording_geometry(handle, geom)
        loaded = read_recording_geometry(handle)
    assert loaded.blanked.sum() == geom.blanked.sum()
    assert len(loaded.overlays) == len(geom.overlays)


def test_a_finite_volume_run_draws_its_domain_faces_once_the_initializer_resolves_them() -> (
    None
):
    """The face map is the initializer's (it resolves the case's boundary conditions
    against the live freestream); the solver has none of its own before then."""
    run_cfg = compose_case("sod/default")
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)

    before = solver.recording_geometry()
    run_initialize(
        solver, run_cfg, resolve_discretization(run_cfg.simulation.discretization)
    )
    after = solver.recording_geometry()

    assert not [layer for layer in before.overlays if layer.kind == "surface"]
    assert [layer for layer in after.overlays if layer.kind == "surface"]
