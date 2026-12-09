# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The background slab writer: `neurde/data/coarse_graining/store/hdf5_slab_async.py`."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.pipeline import coarse_grain_data
from neurde.data.coarse_graining.store.hdf5_slab_async import Hdf5SlabWriteQueue
from neurde.logging import NeurdeProcessLog
from tests.support.rollout_files import written_rollout

logger = NeurdeProcessLog(__name__)


def _datasets(path: Path) -> dict[str, np.ndarray]:
    """Every array of the file at *path*, by name (the VTKHDF view aside)."""
    found: dict[str, np.ndarray] = {}

    def visit(name: str, node: h5py.Dataset | h5py.Group) -> None:
        if isinstance(node, h5py.Dataset) and not name.startswith("VTKHDF"):
            found[name] = node[()]

    with h5py.File(path, "r") as handle:
        handle.visititems(visit)
    return found


@pytest.mark.parametrize("queue_depth", [4, -1], ids=["depth-4", "fixed-default"])
def test_queued_slabs_land_where_they_were_submitted(
    tmp_path: Path, queue_depth: int
) -> None:
    """``queue_depth=-1`` falls back to the default depth; either way the file ends up
    holding every slab at its own rows."""
    path = tmp_path / "slab.h5"
    with h5py.File(path, "w") as handle:
        dataset = handle.create_dataset("d", shape=(4, 8), dtype="f8", chunks=(2, 8))
        queue = Hdf5SlabWriteQueue(
            logger=logger,
            queue_depth=queue_depth,
            queue_memory_fraction=None,
            queue_memory_basis="available",
            queue_memory_depth_cap=None,
        )
        try:
            queue.submit(
                dataset, (slice(0, 2), slice(None)), np.ones((2, 8), dtype=np.float64)
            )
            queue.submit(
                dataset,
                (slice(2, 4), slice(None)),
                np.full((2, 8), 2.0, dtype=np.float64),
            )
        finally:
            queue.finish()

    with h5py.File(path, "r") as handle:
        written = handle["d"][:]
    np.testing.assert_array_equal(written[:2], np.ones((2, 8)))
    np.testing.assert_array_equal(written[2:], np.full((2, 8), 2.0))


def test_a_queue_finished_before_any_slab_still_takes_one(tmp_path: Path) -> None:
    """A memory-sized queue starts its worker on the first slab, so finishing it early
    has no thread to join and must not poison the later submit."""
    queue = Hdf5SlabWriteQueue(
        logger=logger,
        queue_depth=4,
        queue_memory_fraction=0.12,
        queue_memory_basis="available",
        queue_memory_depth_cap=None,
    )
    queue.finish()

    with h5py.File(tmp_path / "late.h5", "w") as handle:
        dataset = handle.create_dataset("d", shape=(2, 4), dtype="f8")
        queue.submit(dataset, (slice(None), slice(None)), np.ones((2, 4)))
        queue.finish()

        np.testing.assert_array_equal(dataset[:], np.ones((2, 4)))


def test_the_async_store_drains_to_the_file_the_sync_store_writes(
    tmp_path: Path,
) -> None:
    """Coarse-graining one rollout with the async writer and without gives the same
    file, dataset by dataset."""
    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path,
        steps=9,
    )
    outputs = {}
    for async_writer in (False, True):
        config = CoarseGrainConfig(
            input_file=rollout,
            output_dir=tmp_path / f"async-{async_writer}",
            tier_layout="flat",
            targets_spatial=[8, 8],
            temporal_factor=2,
            scheduler="sync",
            vorticity="none",
            io={"backend": "hdf5", "compression": None, "async_writer": async_writer},
        )
        coarse_grain_data(config)
        outputs[async_writer] = _datasets(config.output_file_path)

    assert outputs[True].keys() == outputs[False].keys()
    for name, array in outputs[False].items():
        np.testing.assert_array_equal(outputs[True][name], array, err_msg=name)
