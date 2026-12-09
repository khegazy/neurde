# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/rollout_start.py`: the control of the rollout that a start and the
files of a run describe.

The paths and the save flag come from the files, the step counts from the start.
"""

from __future__ import annotations

import os
from pathlib import Path

from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.files import SimulationFiles
from neurde.simulation.rollout_start import RolloutStart
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.solvers import CPU, build_solver

RANK_0 = make_process_config(device=CPU, rank=0, world_size=1, is_distributed=False)


def control_of(tmp_path: Path, *, saves: bool):
    """The control of the smallest case, on files that save or not."""
    run_cfg = compose_case(
        "testing/minimal",
        [f"paths.data_root={tmp_path}", f"io.save_results={str(saves).lower()}"],
    )
    solver, discretization = build_solver(run_cfg)
    files = SimulationFiles.of(run_cfg, RANK_0)
    start = present(RolloutStart.of(solver, run_cfg, discretization, files.checkpoints))
    return files, start, start.control(solver, run_cfg, files, None)


def test_a_run_that_saves_names_its_directory_and_file_in_the_control(
    tmp_path: Path,
) -> None:
    files, start, control = control_of(tmp_path, saves=True)

    assert control.save_results
    assert control.save_dir == os.fspath(files.directory)
    assert control.output_path == os.fspath(files.rollout)
    assert control.pred_length == start.pred_length
    assert control.resume_simulation == start.resumed
    assert control.rollout_total_pred_length == start.total_pred_length
    assert control.resume_completed_sim_steps == start.resume_completed_sim_steps


def test_a_run_that_saves_nothing_names_no_path_and_keeps_no_forecast(
    tmp_path: Path,
) -> None:
    _, _, control = control_of(tmp_path, saves=False)

    assert not control.save_results
    assert control.save_dir == ""
    assert control.output_path is None
    assert not control.record_forecast
