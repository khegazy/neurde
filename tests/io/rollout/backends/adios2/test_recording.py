# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/adios2/recording.py`: what an ADIOS2 rollout keeps across
interrupted jobs, and the geometry it stores.

The resume tests are real interrupted and resumed rollouts of a weakly compressible case
(as for HDF5), compared with the same run left uninterrupted; the geometry tests record
through the recorder the host builds and read the stream back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from neurde.io.rollout.attrs import (
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
)
from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout
from neurde.io.rollout.geometry_metadata import recording_geometry_from_masks
from neurde.io.rollout.read.bp import (
    count_bp_data_steps,
    read_bp_merged_attributes,
    read_bp_step,
)
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import (
    open_recording,
    recorder_for,
)
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    written_rollout,
)
from tests.support.solvers import solver_for

CASE = "testing/minimal_weakly"
GRID = "case.discretization.spatial.grid=[4,4]"
STEPS = 8
SERIES = (
    "observables/density",
    "observables/velocity",
    "mesoscopic/dists/F",
    "initial_conditions/observables/density",
    "initial_conditions/mesoscopic/dists/F",
)


def _series(path: Path) -> dict[str, np.ndarray]:
    datasets = load_bp_rollout(path)
    return {name: np.asarray(datasets[name][...]) for name in SERIES}


@pytest.fixture
def uninterrupted(tmp_path: Path) -> dict[str, np.ndarray]:
    return _series(
        written_rollout(
            CASE, GRID, tmp_path=tmp_path / "straight", steps=STEPS, backend="adios2"
        )
    )


@pytest.mark.parametrize("stop_at", [1, 3, 7], ids=lambda n: f"stopped_after_{n}")
def test_a_resumed_stream_is_the_uninterrupted_one(
    tmp_path: Path, uninterrupted: dict[str, np.ndarray], stop_at: int
) -> None:
    path = interrupted_rollout(
        CASE, GRID, tmp_path=tmp_path, stop_at=stop_at, steps=STEPS, backend="adios2"
    )
    interrupted = read_bp_merged_attributes(str(path))
    assert interrupted[ROLLOUT_STATUS_ATTR] == "interrupted"
    assert int(interrupted[LAST_COMPLETED_STEP_ATTR]) == stop_at

    resumed_path = resumed_rollout(
        CASE, GRID, tmp_path=tmp_path, steps=STEPS, backend="adios2"
    )

    assert count_bp_data_steps(str(resumed_path)) == STEPS
    assert read_bp_merged_attributes(str(resumed_path))[ROLLOUT_STATUS_ATTR] == (
        "complete"
    )
    for name, values in _series(resumed_path).items():
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, uninterrupted[name], rtol=1e-12, atol=1e-14)


def test_a_chain_of_three_jobs_makes_one_gap_free_stream(
    tmp_path: Path, uninterrupted: dict[str, np.ndarray]
) -> None:
    kwargs: dict[str, Any] = {"tmp_path": tmp_path, "steps": STEPS, "backend": "adios2"}
    interrupted_rollout(CASE, GRID, stop_at=3, **kwargs)
    resumed_rollout(CASE, GRID, stop_at=2, **kwargs)
    final = resumed_rollout(CASE, GRID, **kwargs)

    assert count_bp_data_steps(str(final)) == STEPS
    for name, values in _series(final).items():
        np.testing.assert_allclose(values, uninterrupted[name], rtol=1e-12, atol=1e-14)


# ---- geometry -----------------------------------------------------------------------


def test_a_stream_stores_the_geometry_an_h5_file_does(tmp_path: Path) -> None:
    kwargs: dict[str, Any] = {"steps": 3}
    h5 = written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[16]",
        tmp_path=tmp_path / "h",
        **kwargs,
    )
    bp = written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[16]",
        tmp_path=tmp_path / "b",
        backend="adios2",
        **kwargs,
    )

    with GroupedRolloutReader.open(h5) as h5_reader:
        expected = h5_reader.read_geometry_history().base
    with GroupedRolloutReader.open(bp) as bp_reader:
        stored = bp_reader.read_geometry_history().base

    for name in ("fluid", "solid", "blanked"):
        np.testing.assert_array_equal(getattr(stored, name), getattr(expected, name))
    assert [layer.key for layer in stored.overlays] == [
        layer.key for layer in expected.overlays
    ]


def test_a_remask_adds_a_geometry_step_and_no_frame(tmp_path: Path) -> None:
    solver = solver_for(
        "testing/minimal_compressible", "case.discretization.spatial.grid=[4,4]"
    )
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver, {"backend": "adios2"})
    path = open_recording(
        solver, recorder, fields, path=tmp_path / "remask.bp", pred_length=2
    )
    first = solver.recording_geometry()
    assert first is not None
    solid = np.zeros_like(first.solid)
    solid[1, 1] = 1
    remasked = recording_geometry_from_masks(solid=solid)

    payload = solver.payload_for_file(fields.for_recording())
    recorder.record_results(1, payload, 2)
    recorder.record_results(2, payload, 2, geometry=remasked)
    recorder.merge_save_results()

    with GroupedRolloutReader.open(path) as reader:
        history = reader.read_geometry_history()
    np.testing.assert_array_equal(history.base.solid, first.solid)
    np.testing.assert_array_equal(history.at(1).solid, remasked.solid)
    assert list(history.slots) == [1]
    assert count_bp_data_steps(str(path)) == 2
    payload, _ = read_bp_step(str(path), 1)
    assert "observables/density" in payload
    assert torch.is_tensor(fields.observables["density"])
