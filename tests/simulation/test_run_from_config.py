# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/run_from_config.py`: the LBM simulate driver.

The driver runs for real on the smallest LBM case.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.run_from_config import generate_data_from_run_config
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.solvers import CPU


def test_a_run_with_disk_io_off_creates_no_simulation_directory(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    run_cfg = compose_case(
        "testing/minimal",
        [
            "case.discretization.spatial.grid=[4,4]",
            "case.discretization.temporal.grid=2",
            "io.save_results=false",
            f"paths.data_root={data_root}",
        ],
    )

    generate_data_from_run_config(
        run_cfg,
        make_process_config(device=CPU, rank=0, world_size=1, is_distributed=False),
        compile=False,
    )

    assert not data_root.exists()


def test_the_driver_returns_what_the_rollout_did(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "testing/minimal",
        [
            "case.discretization.spatial.grid=[4,4]",
            "case.discretization.temporal.grid=3",
            "io.save_results=false",
            f"paths.data_root={tmp_path / 'datasets'}",
        ],
    )

    stats = generate_data_from_run_config(
        run_cfg,
        make_process_config(device=CPU, rank=0, world_size=1, is_distributed=False),
        compile=False,
    )

    assert stats is not None
    assert stats.stop_reason == "completed"
    assert stats.accepted_steps == 3
    assert stats.reject_count == 0


def test_a_tracked_run_reports_its_normalization_and_its_generation_time(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case(
        "testing/minimal",
        [
            "case.discretization.spatial.grid=[4,4]",
            "case.discretization.temporal.grid=3",
            "io.save_results=false",
            f"paths.data_root={tmp_path / 'datasets'}",
        ],
    )
    tracker = RecordingTracker()

    generate_data_from_run_config(
        run_cfg,
        make_process_config(device=CPU, rank=0, world_size=1, is_distributed=False),
        compile=False,
        tracker=tracker,
    )

    assert any(key.startswith("units/") for key in tracker.run_scalars)
    assert tracker.run_scalars["perf/generation_time_s"] > 0.0


def test_a_multi_rank_run_without_domain_decomposition_is_refused() -> None:
    run_cfg = compose_case("testing/minimal", ["domain_decomposition.enabled=false"])
    process_config = make_process_config(
        is_distributed=True, is_master=True, rank=0, world_size=2, device=CPU
    )

    with pytest.raises(ValueError, match="requires domain_decomposition.enabled=true"):
        generate_data_from_run_config(run_cfg, process_config, compile=False)
