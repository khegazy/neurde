# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/attrs.py`: the names a rollout file's summary attributes carry."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from pathlib import Path

import h5py
import pytest
from neurde.io.rollout.attrs import (
    ACCEPTED_STEPS_ATTR,
    CHARACTERISTIC_SCALES_ATTR,
    DOMAIN_DECOMPOSITION_ATTR,
    LAST_COMPLETED_STEP_ATTR,
    PHYSICAL_DIMENSION_ATTR,
    ROLLOUT_STATUS_ATTR,
    SEGMENT_PRED_LENGTH_ATTR,
    STOP_REASON_ATTR,
    TIME_SLOTS_USED_ATTR,
    TIME_STRIDE_ATTR,
    TOTAL_PRED_LENGTH_ATTR,
    UNITS_ATTR,
)
from neurde.io.rollout.read.bp import read_bp_merged_attributes
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.simulation.rollout_statistics import RolloutStatistics
from tests.support.rollout_files import written_rollout
from tests.support.solvers import solver_for


def test_rollout_file_attrs_name_the_statistics_they_come_from() -> None:
    names = {f.name for f in dataclass_fields(RolloutStatistics)}

    assert ACCEPTED_STEPS_ATTR in names
    assert STOP_REASON_ATTR in names
    assert TIME_SLOTS_USED_ATTR == "time_slots_used"


@pytest.mark.parametrize(
    ("constant", "name"),
    [
        (UNITS_ATTR, "units"),
        (CHARACTERISTIC_SCALES_ATTR, "characteristic_scales"),
        (ROLLOUT_STATUS_ATTR, "neurde_rollout_status"),
        (LAST_COMPLETED_STEP_ATTR, "neurde_last_completed_step"),
        (SEGMENT_PRED_LENGTH_ATTR, "neurde_segment_pred_length"),
        (TOTAL_PRED_LENGTH_ATTR, "neurde_rollout_total_pred_length"),
        (DOMAIN_DECOMPOSITION_ATTR, "domain_decomposition"),
        (TIME_STRIDE_ATTR, "time_stride"),
    ],
)
def test_the_names_on_disk_of_the_attributes_do_not_change(
    constant: str, name: str
) -> None:
    """Files already written carry these names, and the readers look them up."""
    assert constant == name


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_a_finished_rollout_carries_its_status_and_step_counts(
    tmp_path: Path, backend: str
) -> None:
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=2,
        backend=backend,
    )

    if backend == "hdf5":
        with h5py.File(path, "r") as f:
            attributes = dict(f.attrs)
    else:
        attributes = read_bp_merged_attributes(str(path))

    assert set(attributes) >= {
        UNITS_ATTR,
        CHARACTERISTIC_SCALES_ATTR,
        ROLLOUT_STATUS_ATTR,
        LAST_COMPLETED_STEP_ATTR,
        SEGMENT_PRED_LENGTH_ATTR,
        TOTAL_PRED_LENGTH_ATTR,
    }


@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_a_rollout_records_the_physics_dimension_its_grid_holds(
    tmp_path: Path, dimension: int, backend: str
) -> None:
    """
    One-dimensional physics on a two-dimensional grid is recorded as one-dimensional,
    from the run's grid and not from the config the run was composed from.

    A reader of either backend draws that many axes.
    """
    case = (
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        f"++case.physics.parameters.dimension={dimension}",
    )
    assert solver_for(*case).context.grid.physical_dimension == dimension

    path = written_rollout(*case, tmp_path=tmp_path, steps=2, backend=backend)

    if backend == "hdf5":
        with h5py.File(path, "r") as f:
            assert int(f.attrs[PHYSICAL_DIMENSION_ATTR]) == dimension
    else:
        attributes = read_bp_merged_attributes(str(path))
        assert int(attributes[PHYSICAL_DIMENSION_ATTR]) == dimension
    with GroupedRolloutReader(path) as reader:
        assert reader.meta().dimension == dimension


def test_a_rollout_with_out_of_plane_components_is_drawn_on_the_axes_of_its_grid(
    tmp_path: Path,
) -> None:
    """``dimension: 3`` on a two-dimensional grid adds components, not an axis: the file
    records 3, and the reader takes the 2 axes of the grid for what a viewer draws."""
    case = (
        "testing/minimal_compressible_mhd",
        "case.discretization.spatial.grid=[8,8]",
        "++case.physics.parameters.dimension=3",
    )
    context = solver_for(*case).context
    assert (context.grid.physical_dimension, context.grid.D) == (3, 2)

    path = written_rollout(*case, tmp_path=tmp_path, steps=2, backend="hdf5")

    with h5py.File(path, "r") as f:
        assert int(f.attrs[PHYSICAL_DIMENSION_ATTR]) == 3
        assert f["observables/velocity"].shape[:2] == (1, 3)
    with GroupedRolloutReader(path) as reader:
        assert reader.meta().dimension == 2
