# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The recorder's `RecordPolicy` (`ResultRecorder.record_policy`): which leaves of a real
carrier reach the file.

The recorder is the one the solver builds for a real 4 x 4 compressible solver; the
carrier is a uniform state on it, so every leaf is one the production run names.
"""

from __future__ import annotations

from pathlib import Path

import h5py
from neurde.fields.recording import RecordPolicy
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import open_recording, recorder_for
from tests.support.solvers import solver_for

CASE = "testing/minimal_compressible"
GRID = "case.discretization.spatial.grid=[4,4]"


def test_the_default_policy_records_every_leaf_the_carrier_holds(
    tmp_path: Path,
) -> None:
    solver = solver_for(CASE, GRID)
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver)

    path = open_recording(
        solver, recorder, fields, path=tmp_path / "all.h5", pred_length=2
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert set(fields.observables) <= set(f["observables"].keys())
        assert {"F"} <= set(f["mesoscopic/dists"].keys())


def test_an_allowlist_keeps_only_the_leaves_it_names(tmp_path: Path) -> None:
    solver = solver_for(CASE, GRID)
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver)
    recorder.record_policy = RecordPolicy(
        observables=("density",), mesoscopic=("F",), forcing=()
    )

    path = open_recording(
        solver, recorder, fields, path=tmp_path / "filtered.h5", pred_length=2
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert "observables/density" in f
        assert "initial_conditions/observables/density" in f
        assert "observables/velocity" not in f
        assert "mesoscopic/dists/F" in f
        assert "initial_conditions/mesoscopic/dists/F" in f
        assert "mesoscopic/dists/G" not in f
        assert "mesoscopic/stability_scale" not in f
        assert "forcing" not in f
