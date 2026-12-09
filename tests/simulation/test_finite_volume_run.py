# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/run_from_config.py` on a finite-volume case.

The driver runs for real on a small Sod grid; what it says about its rollout is read
from the log it writes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.run_from_config import generate_data_from_run_config
from tests.support.cases import compose_case
from tests.support.solvers import CPU

GRID = "case.discretization.spatial.grid=[16]"


def _process_config():
    return make_process_config(device=CPU, rank=0, world_size=1, is_distributed=False)


def test_a_run_with_disk_io_off_still_runs_its_adaptive_horizon(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Regression: with ``save_results=false`` the save config was dropped and an adaptive run
    was routed to ``pred_length=1``. It must run to its ``t_end``.
    """
    caplog.set_level("INFO")
    run_cfg = compose_case("sod/default", [GRID, "io.save_results=false"])

    generate_data_from_run_config(run_cfg, _process_config(), compile=False)

    finished = [
        message
        for message in (record.getMessage() for record in caplog.records)
        if message.startswith("Rollout finished")
    ]
    assert len(finished) == 1
    stop_reason = re.search(r"stop_reason=(\w+)", finished[0])
    accepted = re.search(r"accepted=(\d+)", finished[0])
    assert stop_reason is not None and accepted is not None
    assert stop_reason.group(1) == "target_reached"
    assert int(accepted.group(1)) >= 2


def test_a_run_with_disk_io_off_creates_no_simulation_directory(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    run_cfg = compose_case(
        "sod/default", [GRID, "io.save_results=false", f"paths.data_root={data_root}"]
    )

    generate_data_from_run_config(run_cfg, _process_config(), compile=False)

    assert not data_root.exists()


def test_a_multi_rank_finite_volume_launch_is_refused_up_front() -> None:
    """Every rank would otherwise integrate the whole domain, or a slice with no halo
    exchange: either is wrong, so nothing is built."""
    run_cfg = compose_case("sod/default", [GRID, "io.save_results=false"])
    ranks = make_process_config(device=CPU, rank=0, world_size=2, is_distributed=True)

    with pytest.raises(ValueError, match="single rank"):
        generate_data_from_run_config(run_cfg, ranks, compile=False)
