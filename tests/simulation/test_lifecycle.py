# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/lifecycle.py`: what an interrupted rollout leaves for a resume.

The checkpoints are written by real runs a Slurm walltime preempt stops
(`tests.support.rollout_files.interrupted_rollout`) and read back from disk.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.checkpoints.simulation import load_simulation_checkpoint
from tests.support.rollout_files import interrupted_rollout, simulation_checkpoint_of

GRID = "case.discretization.spatial.grid=[8,8]"


def _states(case: str, tmp_path: Path) -> dict[str, dict[str, object]]:
    rollout = interrupted_rollout(case, GRID, tmp_path=tmp_path, stop_at=2, steps=5)
    payload = load_simulation_checkpoint(
        simulation_checkpoint_of(rollout), torch.device("cpu")
    )
    return payload["states"]


def test_a_run_whose_components_carry_nothing_checkpoints_no_states(
    tmp_path: Path,
) -> None:
    states = _states("testing/minimal_weakly", tmp_path)

    assert states == {}


def test_a_stateless_law_checkpoints_nothing(tmp_path: Path) -> None:
    """Every checkpoint is in the half-force convention, so there is nothing for a law
    with no carry to say."""
    states = _states("testing/minimal", tmp_path)

    assert "forcing_term" not in states.get("components", {})


def test_a_controlled_forced_run_checkpoints_the_control_engine(
    tmp_path: Path,
) -> None:
    """A run resumed without the control engine's slice is driven from its defaults."""
    states = _states("testing/control_forcing_ramp", tmp_path)

    assert set(states) == {"runtime"}
    assert {"step_offset", "runtime_control"} <= set(states["runtime"])


@pytest.mark.parametrize("stop_at", [1, 3])
def test_the_checkpoint_is_named_by_the_step_the_run_was_stopped_at(
    tmp_path: Path, stop_at: int
) -> None:
    rollout = interrupted_rollout(
        "testing/minimal", GRID, tmp_path=tmp_path, stop_at=stop_at, steps=5
    )

    assert (
        simulation_checkpoint_of(rollout).name
        == f"simulation_checkpoint_step-{stop_at}.pt"
    )
