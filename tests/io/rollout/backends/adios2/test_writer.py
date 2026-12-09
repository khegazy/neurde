# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/adios2/writer.py`: the step writer's finalize metadata,
appending after a given step, and its drain estimate.

The writer is the real :class:`Adios2StepWriter` (BP5) on a file under ``tmp_path``; the
metadata it stamps is read back through the BP reader.
"""

from __future__ import annotations

import json
from pathlib import Path

import adios2
import numpy as np
import pytest
import torch
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import (
    ACCEPTED_STEPS_ATTR,
    STOP_REASON_ATTR,
    TIME_SLOTS_USED_ATTR,
)
from neurde.io.rollout.backends.adios2 import Adios2StepWriter
from neurde.io.rollout.backends.adios2.transport import WriterMode
from neurde.io.rollout.finalize import build_rollout_summary_metadata
from neurde.io.rollout.read.bp import open_bp_stream, read_bp_merged_attributes
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import make_process_config


def _writer(
    path: Path, *, mode: WriterMode = "write", append_after_steps: int | None = None
) -> Adios2StepWriter:
    return Adios2StepWriter(
        output_path=str(path),
        process_config=make_process_config(is_master=True, rank=0, world_size=1),
        domain_decomposition=DomainDecomposition.disabled(),
        io_config=IOConfig(backend="adios2", adios2={"engine": "BP5"}),
        mode=mode,
        append_after_steps=append_after_steps,
    )


def test_the_writer_stamps_the_summary_of_an_adaptive_run(tmp_path: Path) -> None:
    path = tmp_path / "rollout.bp"
    disc = DiscretizationConfig(
        spatial={"type": "provided", "grid": [8], "resolution": 0.1},
        temporal={"type": "provided", "grid": 100, "resolution": 0.01},
    )
    metadata = build_rollout_summary_metadata(
        accepted_steps=7,
        time_slots_used=10,
        stop_reason="completed",
        discretization=disc,
        elapsed_time=0.42,
    )
    writer = _writer(path)
    try:
        writer.write_step({"observables/density": [1.0, 2.0]})
        writer.write_metadata(metadata)
    finally:
        writer.close()

    attrs = read_bp_merged_attributes(str(path))

    assert attrs[ACCEPTED_STEPS_ATTR] == "7"
    assert attrs[TIME_SLOTS_USED_ATTR] == "10"
    assert attrs[STOP_REASON_ATTR] == "completed"
    stamped = json.loads(attrs["discretization"])
    assert stamped["temporal"]["type"] == "adaptive"
    assert stamped["temporal"]["grid"] == 7


def test_a_writer_that_appends_to_an_existing_file_stamps_its_summary(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rollout.bp"
    first = _writer(path)
    try:
        first.write_step({"observables/density": [1.0]})
    finally:
        first.close()

    metadata = build_rollout_summary_metadata(
        accepted_steps=3, time_slots_used=5, stop_reason="solver_stopped"
    )
    appended = _writer(path, mode="append", append_after_steps=1)
    try:
        appended.write_step({"observables/density": [2.0]})
        appended.write_metadata(metadata)
    finally:
        appended.close()

    attrs = read_bp_merged_attributes(str(path))

    assert attrs[ACCEPTED_STEPS_ATTR] == "3"
    assert attrs[TIME_SLOTS_USED_ATTR] == "5"
    assert attrs[STOP_REASON_ATTR] == "solver_stopped"


def _read_steps(path: Path) -> list[int]:
    values: list[int] = []
    with adios2.Stream(str(path), "r") as stream:
        for _ in stream.steps():
            values.append(int(np.asarray(stream.read("x")).reshape(-1)[0]))
    return values


def _write_values(
    path: Path,
    values: range | list[int],
    *,
    mode: WriterMode = "write",
    append_after_steps: int | None = None,
) -> None:
    writer = _writer(path, mode=mode, append_after_steps=append_after_steps)
    try:
        for value in values:
            writer.write_step({"x": np.asarray([value], dtype=np.int32)})
    finally:
        writer.close()


@pytest.mark.parametrize(
    ("written", "keep", "appended", "expected"),
    [
        (5, 3, [30, 31], [0, 1, 2, 30, 31]),
        (4, 2, [20, 21], [0, 1, 20, 21]),
        (5, 5, list(range(5, 11)), list(range(11))),
    ],
    ids=["truncates the tail", "truncates and appends", "resume-style gap fill"],
)
def test_appending_after_n_steps_keeps_the_first_n_and_continues_there(
    tmp_path: Path, written: int, keep: int, appended: list[int], expected: list[int]
) -> None:
    """A resumed segment replaces everything the checkpoint did not cover: the steps
    past ``append_after_steps`` are dropped, the new ones follow the kept ones."""
    path = tmp_path / "rollout.bp"
    _write_values(path, range(written))

    _write_values(path, appended, mode="append", append_after_steps=keep)

    assert _read_steps(path) == expected


def test_the_drain_estimate_is_positive_before_and_after_timed_steps(
    tmp_path: Path,
) -> None:
    writer = _writer(tmp_path / "rollout.bp")
    try:
        assert writer.estimated_drain_seconds() > 0.0
        for value in range(40):
            writer.write_step({"x": np.asarray([value], dtype=np.int32)})
        assert writer.estimated_drain_seconds() > 0.0
    finally:
        writer.close()


def test_a_boolean_mask_is_written_and_reads_back_as_the_same_cells(
    tmp_path: Path,
) -> None:
    """ADIOS2 has no boolean type: a rollout with an obstacle stopped on the mask of its
    fluid cells before the writer stored it as bytes."""
    path = tmp_path / "rollout.bp"
    mask = np.zeros((4, 3), dtype=bool)
    mask[1:3, 1] = True
    writer = _writer(path)
    try:
        writer.write_step({"obstacles/fluid_mask": mask})
        writer.write_step({"obstacles/fluid_mask": torch.from_numpy(mask)})
    finally:
        writer.close()

    with open_bp_stream(str(path)) as stream:
        stored = [np.asarray(stream.read("obstacles/fluid_mask")) for _ in stream]

    assert len(stored) == 2
    for array in stored:
        np.testing.assert_array_equal(array != 0, mask)
