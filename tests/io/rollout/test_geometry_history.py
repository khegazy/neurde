# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The geometry of a rollout whose obstacle moves: each saved frame keeps the masks it was
computed with, in both backends.

The recorder tests drive the recorder the host builds with a geometry that changes from
step to step, as a solver whose obstacle moved would. The last tests run a real case
whose cylinder travels and draw its frames.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.backends.hdf5.geometry import append_geometry_change
from neurde.io.rollout.geometry_metadata import (
    GeometryHistory,
    RecordingGeometry,
    recording_geometry_from_masks,
)
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import open_recording, recorder_for
from tests.support.solvers import solver_for

GRID = (8, 6)
BACKENDS = ["hdf5", "adios2"]


def _solid_at(column: int) -> RecordingGeometry:
    """A geometry whose only solid cell is in *column*, row 2."""
    solid = np.zeros(GRID, dtype=np.uint8)
    solid[column, 2] = 1
    return recording_geometry_from_masks(solid=solid)


def _recorded(
    tmp_path: Path,
    backend: str,
    columns: list[int | None],
    *,
    frames: int | None = None,
) -> GeometryHistory:
    """
    The history of a rollout that records one frame for each of *columns*.

    A column is where the solid cell is for that frame. ``None`` leaves the geometry as it
    was and passes none.
    """
    solver = solver_for(
        "testing/minimal_weakly", f"case.discretization.spatial.grid={list(GRID)}"
    )
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver, {"backend": backend})
    suffix = "bp" if backend == "adios2" else "h5"
    n = len(columns)
    path = open_recording(
        solver,
        recorder,
        fields,
        path=tmp_path / f"moving.{suffix}",
        pred_length=n,
        geometry=_solid_at(0),
    )
    payload = solver.payload_for_file(fields.for_recording())
    for step, column in enumerate(columns, start=1):
        geometry = None if column is None else _solid_at(column)
        recorder.record_results(step, payload, n, geometry=geometry)
    recorder.merge_save_results()
    with GroupedRolloutReader.open(path) as reader:
        history = reader.read_geometry_history()
        # An HDF5 history reads from the open file, so read every change before it closes.
        changes = [history.at(int(slot)) for slot in history.slots]
    return GeometryHistory(
        base=history.base, slots=history.slots, load=changes.__getitem__
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_frame_has_the_masks_it_was_computed_with(
    tmp_path: Path, backend: str
) -> None:
    history = _recorded(tmp_path, backend, [1, 2, 3, 4])

    assert list(history.slots) == [0, 1, 2, 3]
    np.testing.assert_array_equal(history.base.solid, _solid_at(0).solid)
    for slot, column in enumerate([1, 2, 3, 4]):
        np.testing.assert_array_equal(history.at(slot).solid, _solid_at(column).solid)
        np.testing.assert_array_equal(
            history.at(slot).fluid, 1 - _solid_at(column).solid
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_geometry_that_never_changes_records_no_history(
    tmp_path: Path, backend: str
) -> None:
    history = _recorded(tmp_path, backend, [None, None, None])

    assert not history.moves
    np.testing.assert_array_equal(history.at(2).solid, history.base.solid)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_frame_that_did_not_change_the_masks_keeps_the_last_ones(
    tmp_path: Path, backend: str
) -> None:
    history = _recorded(tmp_path, backend, [None, 3, None, None, 5])

    assert list(history.slots) == [1, 4]
    np.testing.assert_array_equal(history.at(0).solid, history.base.solid)
    for slot in (1, 2, 3):
        np.testing.assert_array_equal(history.at(slot).solid, _solid_at(3).solid)
    np.testing.assert_array_equal(history.at(4).solid, _solid_at(5).solid)


@pytest.mark.parametrize("backend", BACKENDS)
def test_remasks_between_two_saved_frames_record_the_last_one(
    tmp_path: Path, backend: str
) -> None:
    """
    A run that saves every 25 steps remasks 25 times between frames.

    The solver passes the geometry that the frame was computed with, once. The file
    records it as one change.
    """
    solver = solver_for(
        "testing/minimal_weakly", f"case.discretization.spatial.grid={list(GRID)}"
    )
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver, {"backend": backend})
    suffix = "bp" if backend == "adios2" else "h5"
    path = open_recording(
        solver,
        recorder,
        fields,
        path=tmp_path / f"every.{suffix}",
        pred_length=1,
        geometry=_solid_at(0),
    )
    for _ in (1, 2, 3):
        recorder.note_geometry_changed()
    payload = solver.payload_for_file(fields.for_recording())
    recorder.record_results(1, payload, 1, geometry=_solid_at(3))
    recorder.merge_save_results()

    with GroupedRolloutReader.open(path) as reader:
        history = reader.read_geometry_history()
        assert list(history.slots) == [0]
        np.testing.assert_array_equal(history.at(0).solid, _solid_at(3).solid)


def test_an_hdf5_history_grows_by_one_entry_for_each_change(tmp_path: Path) -> None:
    solver = solver_for(
        "testing/minimal_weakly", f"case.discretization.spatial.grid={list(GRID)}"
    )
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver, {"backend": "hdf5"})
    path = open_recording(
        solver,
        recorder,
        fields,
        path=tmp_path / "grow.h5",
        pred_length=3,
        geometry=_solid_at(0),
    )
    payload = solver.payload_for_file(fields.for_recording())
    for step in (1, 2, 3):
        recorder.record_results(step, payload, 3, geometry=_solid_at(step))
    recorder.merge_save_results()

    with h5py.File(path, "r") as file:
        history = file["geometry/history"]
        assert history["slot"].shape == (3,)
        assert history["solid"].shape == (3, *GRID)
        assert history["solid"].chunks == (1, *GRID)
        np.testing.assert_array_equal(
            file["geometry/masks/solid"][()], _solid_at(0).solid
        )


def test_a_change_at_the_slot_of_the_last_one_replaces_it(tmp_path: Path) -> None:
    path = tmp_path / "same.h5"
    with h5py.File(path, "w") as file:
        root = file.create_group("geometry")
        root.create_group("overlays")
        append_geometry_change(file, 4, _solid_at(1))
        append_geometry_change(file, 4, _solid_at(2))

        assert file["geometry/history/slot"].shape == (1,)
        np.testing.assert_array_equal(
            file["geometry/history/solid"][0], _solid_at(2).solid
        )


def test_a_change_before_the_last_one_is_refused(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "back.h5", "w") as file:
        file.create_group("geometry").create_group("overlays")
        append_geometry_change(file, 4, _solid_at(1))

        with pytest.raises(ValueError, match="before its last change"):
            append_geometry_change(file, 3, _solid_at(2))


def test_the_geometry_at_a_slot_is_the_last_change_at_or_before_it() -> None:
    base, early, late = _solid_at(0), _solid_at(1), _solid_at(2)
    history = GeometryHistory(
        base=base,
        slots=np.array([3, 7]),
        load=[early, late].__getitem__,
    )

    assert history.at(0) is base
    assert history.at(2) is base
    assert history.at(3) is early
    assert history.at(6) is early
    assert history.at(7) is late
    assert history.at(100) is late
