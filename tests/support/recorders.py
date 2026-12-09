# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Recorders of a real solver, for tests of what a rollout writes about its physics."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from neurde.config.components.io import IOConfig
from neurde.fields import Fields
from neurde.io.gather.recorder import ResultRecorder
from neurde.io.rollout.backends.adios2.recording import Adios2Recording
from neurde.io.rollout.geometry_metadata import RecordingGeometry
from neurde.solver.base import BaseSolver


def adios2_metadata(solver: BaseSolver) -> dict[str, str]:
    """
    The attributes the ADIOS2 backend stamps on a file recorded from *solver*.

    Built on the recorder the solver builds for itself, as the writer does when it opens
    the stream.
    """
    recorder = ResultRecorder(solver.context, solver.logger)
    return Adios2Recording(recorder).metadata_attributes(
        solver.file_attributes(None), solver.file_obstacles()
    )


def file_contents(solver: BaseSolver, fields: Fields) -> dict[str, Any]:
    """
    What *solver* says to a recorder that opens a file from *fields*.

    The keyword arguments of `make_output_file` that carry the first state, the
    attributes, the geometry and the obstacles of the run.
    """
    return {
        "initial": solver.payload_for_file(fields.for_recording()),
        "attributes": solver.file_attributes(None),
        "geometry": solver.recording_geometry(),
        "obstacles": solver.file_obstacles(),
    }


def recorder_for(
    solver: BaseSolver, io: Mapping[str, str | int | bool] | None = None
) -> ResultRecorder:
    """
    The recorder that *solver* builds, with ``io`` settings as an ``IOConfig``.

    The recorder reads *solver* itself; *io* is
    ``{key: value}`` of the ``io:`` block (``{"expandable_time_axis": True}``). Build the
    solver on a small grid (``solver_for(case, "case.discretization.spatial.grid=[4,4]")``)
    so the arrays it records stay small. A shared (`solver_for`) solver is only read.
    """
    recorder = ResultRecorder(solver.context, solver.logger)
    recorder.io_config = IOConfig.model_validate(dict(io or {}))
    return recorder


def open_recording(
    solver: BaseSolver,
    recorder: ResultRecorder,
    fields: Fields,
    *,
    path: Path,
    pred_length: int,
    resume_completed_sim_steps: int = 0,
    geometry: RecordingGeometry | None = None,
) -> Path:
    """
    Open *recorder*'s output at *path* for a rollout of *pred_length* steps from
    *fields*.

    The recorder's own `make_output_file`, opened with what *solver* says of *fields*:
    the file (or ``.bp`` stream) is created with the initial condition taken from
    *fields*; ``resume_completed_sim_steps`` > 0 reopens
    an existing file as a resumed segment. Steps are then fed to
    ``recorder.record_results(step, solver.payload_for_file(fields.for_recording()),
    pred_length)`` and the file closed with ``recorder.merge_save_results()``.
    *geometry* replaces the geometry that the file opens with, as a solver that starts
    with another one would give it.
    """
    contents = file_contents(solver, fields)
    if geometry is not None:
        contents["geometry"] = geometry
    opened = recorder.make_output_file(
        contents.pop("initial"),
        path.parent,
        None,
        pred_length,
        torch.device("cpu"),
        io_config=recorder.io_config,
        resume_simulation=resume_completed_sim_steps > 0,
        resume_completed_sim_steps=resume_completed_sim_steps,
        total_pred_length=pred_length,
        output_path=path,
        **contents,
    )
    assert opened is not None
    return Path(opened)
