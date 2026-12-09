# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/hdf5/async_writer.py`: the writer thread changes when bytes
reach the disk, never which bytes.

The same case is written once with the synchronous writer and once with the async one,
and the two files are compared dataset by dataset.
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import h5py
import numpy as np
import pytest
from hypothesis import given, settings
from neurde.io.rollout.attrs import (
    ROLLOUT_STATUS_ATTR,
)
from tests.support.assertions import log_messages
from tests.support.cases import MINIMAL_FINITE_VOLUME_CASE
from tests.support.externals import slurm_remaining_seconds, slurm_unreachable_after
from tests.support.rollout_files import simulation_checkpoint_of, written_rollout
from tests.support.strategies import save_cadences, switches

CASE = MINIMAL_FINITE_VOLUME_CASE
STEPS = 6
RUN_ATTRS = ("accepted_steps", "time_slots_used", "stop_reason")


def _contents(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Every dataset outside the sidecar and the run's summary attributes."""
    arrays: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:

        def visit(name: str, node: h5py.Dataset | h5py.Group) -> None:
            if isinstance(node, h5py.Dataset) and not name.startswith("VTKHDF"):
                arrays[name] = node[...]

        f.visititems(visit)
        attrs = {key: str(f.attrs.get(key)) for key in RUN_ATTRS}
    return arrays, attrs


@pytest.mark.property
@settings(max_examples=5)
@given(cadence=save_cadences(maximum=4), trim=switches())
def test_an_async_written_adaptive_rollout_is_the_sync_written_one(
    cadence: int, trim: bool
) -> None:
    """Every dataset, the used time slots and the stop attributes agree for any
    cadence."""
    io = {"save_every_n": cadence, "trim_unused_time_slots": trim}
    with tempfile.TemporaryDirectory() as directory:
        sync_arrays, sync_attrs = _contents(
            written_rollout(
                CASE,
                tmp_path=Path(directory) / "sync",
                steps=STEPS,
                io={**io, "async_writer": False},
            )
        )
        async_arrays, async_attrs = _contents(
            written_rollout(
                CASE,
                tmp_path=Path(directory) / "async",
                steps=STEPS,
                io={**io, "async_writer": True},
            )
        )

    assert async_attrs == sync_attrs
    assert async_arrays.keys() == sync_arrays.keys()
    for name, values in sync_arrays.items():
        np.testing.assert_array_equal(async_arrays[name], values)


@pytest.mark.parametrize("async_writer", [True, False])
@pytest.mark.parametrize("staging_depth", [1, 8])
def test_a_rollout_staged_in_reusable_buffers_is_the_one_cloned_into_fresh_memory(
    async_writer: bool, staging_depth: int, tmp_path: Path
) -> None:
    """Staging changes the memory a snapshot waits in, never the bytes written."""
    cloned = _contents(
        written_rollout(
            CASE,
            tmp_path=tmp_path / "cloned",
            steps=STEPS,
            io={"async_writer": False, "staging_depth": 0},
        )
    )
    staged = _contents(
        written_rollout(
            CASE,
            tmp_path=tmp_path / "staged",
            steps=STEPS,
            io={"async_writer": async_writer, "staging_depth": staging_depth},
        )
    )

    assert staged[1] == cloned[1]
    assert staged[0].keys() == cloned[0].keys()
    for name, values in cloned[0].items():
        np.testing.assert_array_equal(staged[0][name], values)


@pytest.mark.parametrize(("staging_depth", "depth"), [(3, 3), (0, None)])
def test_the_writer_queue_holds_no_more_snapshots_than_are_staged(
    staging_depth: int,
    depth: int | None,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With staging on, the memory-sized queue is capped by ``io.staging_depth``; with
    it off the queue is as deep as the memory fraction allows."""
    caplog.set_level("INFO")

    written_rollout(
        CASE,
        tmp_path=tmp_path,
        steps=STEPS,
        io={
            "async_writer": True,
            "async_queue_memory_fraction": 0.5,
            "staging_depth": staging_depth,
        },
    )

    resolved = [
        int(message.split("effective_depth=")[1].split()[0])
        for message in log_messages(caplog)
        if "effective_depth=" in message
    ]
    assert len(resolved) == 1
    if depth is None:
        assert resolved[0] > 3
    else:
        assert resolved[0] == depth


def test_a_slurm_preempt_stops_an_async_rollout_with_a_checkpoint_to_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The writer re-checks the walltime while it waits on the queue, not only at step
    boundaries, so a full async queue cannot hold the job past its end time."""
    slurm_remaining_seconds(monkeypatch, 0.0)

    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=STEPS,
        io={"async_writer": True},
    )

    assert simulation_checkpoint_of(rollout).exists()


def test_a_rollout_that_fails_leaves_no_writer_thread_and_a_failed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A rollout that raises mid-way stops its async writer (a live worker would keep
    the process from exiting) and stamps the file it left open as failed."""
    answered = slurm_unreachable_after(monkeypatch, 2)

    with pytest.raises(ConnectionError):
        written_rollout(
            "testing/minimal",
            "case.discretization.spatial.grid=[4,4]",
            tmp_path=tmp_path,
            steps=STEPS,
            io={"async_writer": True},
        )

    assert len(answered) == 2
    assert not [t for t in threading.enumerate() if t.name == "neurde-hdf5-writer"]
    (rollout,) = tmp_path.rglob("rollout.h5")
    with h5py.File(rollout, "r") as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "failed"
