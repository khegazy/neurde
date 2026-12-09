# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The geometry of a rollout on the coarse grid: `neurde/data/coarse_graining/ops/masks.py`.

A coarse file that keeps ``geometry/`` carries masks on its own grid, because they
describe the cells of the fields beside them. The fine file is a real rollout of the
periodic ``testing/minimal`` box whose geometry is overwritten with a known one: a wall
one fine cell thick, an overlay on it, and a history of three changes of the wall.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.ops.masks import coarse_history_entries
from neurde.data.coarse_graining.pipeline import coarse_grain_data
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from tests.support.rollout_files import written_rollout

GRID = 16
FRAMES = 8
WALL_COLUMN = 5
"""The solid wall: column 5 of the fine grid, one cell thick."""
CHANGE_SLOTS = [1, 4, 7]
"""The fine time slots at which the wall moves one column to the right."""


def _solid(column: int) -> np.ndarray:
    solid = np.zeros((GRID, GRID), dtype=np.uint8)
    solid[column] = 1
    return solid


@pytest.fixture(scope="module")
def fine_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A fine rollout whose geometry is a thin wall that moves at ``CHANGE_SLOTS``."""
    source = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path_factory.mktemp("source"),
        steps=FRAMES,
    )
    path = tmp_path_factory.mktemp("walled") / "rollout.h5"
    shutil.copy(source, path)
    solid = _solid(WALL_COLUMN)
    with h5py.File(path, "r+") as f:
        masks = f["geometry/masks"]
        masks["solid"][...] = solid
        masks["blanked"][...] = solid
        masks["fluid"][...] = 1 - solid
        layer = f["geometry"].require_group("overlays").create_group("overlay_0")
        layer.attrs["key"] = "wall"
        layer.attrs["label"] = "Wall"
        layer.attrs["color"] = "#000000"
        layer.attrs["kind"] = "surface"
        layer.attrs["fill_interior"] = False
        layer.attrs["hatch"] = ""
        layer.create_dataset("mask", data=solid)
        history = f["geometry"].create_group("history")
        history.create_dataset("slot", data=np.asarray(CHANGE_SLOTS, dtype=np.int64))
        moved = np.stack(
            [_solid(WALL_COLUMN + 1 + i) for i in range(len(CHANGE_SLOTS))]
        )
        history.create_dataset("solid", data=moved)
        history.create_dataset("blanked", data=moved)
        history.create_dataset("overlay_0", data=moved)
    return path


def _coarse(fine: Path, tmp_path: Path, *, temporal_factor: int) -> CoarseGrainConfig:
    return CoarseGrainConfig(
        input_file=fine,
        output_dir=tmp_path / "out",
        tier_layout="flat",
        targets_spatial=[GRID // 2, GRID // 2],
        temporal_factor=temporal_factor,
        time_method="last",
        scheduler="sync",
        filter="box",
        vorticity="none",
        io={"backend": "hdf5", "compression": None, "async_writer": False},
    )


def test_the_masks_follow_the_fields_to_the_coarse_grid(
    fine_rollout: Path, tmp_path: Path
) -> None:
    """A wall one fine cell thick flags its coarse cell, and ``fluid`` stays the
    complement of ``solid``."""
    config = _coarse(fine_rollout, tmp_path, temporal_factor=2)

    coarse_grain_data(config)

    expected = np.zeros((GRID // 2, GRID // 2), dtype=np.uint8)
    expected[WALL_COLUMN // 2] = 1
    with h5py.File(config.output_file_path) as f:
        assert f["observables/density"].shape[-2:] == expected.shape
        for name in ("solid", "blanked"):
            np.testing.assert_array_equal(f[f"geometry/masks/{name}"][()], expected)
        np.testing.assert_array_equal(f["geometry/masks/fluid"][()], 1 - expected)
        np.testing.assert_array_equal(
            f["geometry/overlays/overlay_0/mask"][()], expected
        )
        assert f["geometry/overlays/overlay_0"].attrs["key"] == "wall"
        assert f["geometry/masks/solid"].dtype == np.uint8


def test_the_history_of_a_moving_wall_is_on_the_coarse_grid_and_the_coarse_clock(
    fine_rollout: Path, tmp_path: Path
) -> None:
    """With ``last``, coarse frame ``k`` shows fine slot ``2k + 1``: the change at slot
    1 is seen by frame 0, the one at 4 by frame 2, and the one at 7 by frame 3."""
    config = _coarse(fine_rollout, tmp_path, temporal_factor=2)

    coarse_grain_data(config)

    with GroupedRolloutReader.open(config.output_file_path) as reader:
        history = reader.read_geometry_history()
        assert history.slots.tolist() == [0, 2, 3]
        for slot, column in zip(history.slots, (6, 7, 8), strict=True):
            wall = np.zeros((GRID // 2, GRID // 2), dtype=np.uint8)
            wall[column // 2] = 1
            np.testing.assert_array_equal(history.at(int(slot)).solid, wall)


def test_changes_on_one_coarse_frame_keep_the_last() -> None:
    """Slots 0, 1 and 2 are all seen first by frame 0, whose picked fine frame is 3."""
    keep, slots = coarse_history_entries(
        np.asarray([0, 1, 2, 9]), temporal_factor=4, time_method="last", n_frames=3
    )

    assert keep.tolist() == [2, 3]
    assert slots.tolist() == [0, 2]
