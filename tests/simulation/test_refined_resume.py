# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A refined run resumed from its checkpoint: the patch is carried with the coarse level, so an
interrupted run continues as the straight one does.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from neurde.checkpoints.simulation import load_simulation_checkpoint
from tests.solver.lbm.amr.test_refined_run import CASE, RUN
from tests.support.finite_volume_amr import CASE as FINITE_VOLUME_CASE
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    simulation_checkpoint_of,
    written_rollout,
)

STEPS = 30
STOP = 10


def densities(rollout: Path) -> np.ndarray:
    with h5py.File(rollout, "r") as file:
        return np.asarray(file["observables/density"])


def test_a_resumed_refined_run_is_the_straight_run(tmp_path: Path) -> None:
    """The coarse level near the patch is made of what the patch sent it, so a resume
    that seeded the patch again from the coarse level would not continue the straight
    run."""
    straight = written_rollout(CASE, *RUN, tmp_path=tmp_path / "straight", steps=STEPS)
    interrupted_rollout(
        CASE, *RUN, tmp_path=tmp_path / "resumed", stop_at=STOP, steps=STEPS
    )
    resumed = resumed_rollout(CASE, *RUN, tmp_path=tmp_path / "resumed", steps=STEPS)

    expected, observed = densities(straight), densities(resumed)

    assert expected.shape[2] == STEPS
    assert float(np.abs(expected[:, :, -1] - expected[:, :, 0]).max()) > 1e-6, (
        "a state that does not move proves nothing"
    )
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-13)


def test_the_checkpoint_of_a_refined_run_carries_the_patch(tmp_path: Path) -> None:
    rollout = interrupted_rollout(
        CASE, *RUN, tmp_path=tmp_path, stop_at=STOP, steps=STEPS
    )

    payload = load_simulation_checkpoint(
        simulation_checkpoint_of(rollout), torch.device("cpu")
    )

    patch = payload.get("states", {})["components"]["patch"]
    assert patch["dists"]["F"].shape == (1, 9, 36, 64)


FINITE_VOLUME_RUN = (
    "++case.refinement={lo: [8, 8], hi: [24, 24], ratio: 2}",
    "++case.discretization.temporal.length=1.0",
)
"""The finite-volume box with its middle half refined, run to a time (the steps are the
cap)."""
FINITE_VOLUME_STEPS = 60


def test_a_resumed_refined_finite_volume_run_is_the_straight_run(
    tmp_path: Path,
) -> None:
    """The patch's time-step policy is carried too, so the resumed steps are the
    straight run's, as well as the patch's populations."""
    straight = written_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path / "straight",
        steps=FINITE_VOLUME_STEPS,
    )
    interrupted_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path / "resumed",
        stop_at=3,
        steps=FINITE_VOLUME_STEPS,
    )
    resumed = resumed_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path / "resumed",
        steps=FINITE_VOLUME_STEPS,
    )

    expected, observed = densities(straight), densities(resumed)

    assert float(np.abs(expected[:, :, -1] - expected[:, :, 0]).max()) > 1e-6
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-12)


def test_the_checkpoint_of_a_refined_finite_volume_run_carries_what_the_patches_solver_does(
    tmp_path: Path,
) -> None:
    rollout = interrupted_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path,
        stop_at=3,
        steps=FINITE_VOLUME_STEPS,
    )

    payload = load_simulation_checkpoint(
        simulation_checkpoint_of(rollout), torch.device("cpu")
    )

    components = payload.get("states", {})["components"]
    assert "patch" in components
    # the patch's solver stepped a half of the coarse step
    assert components["patch/force_applicator"]["offset_dt"] == pytest.approx(
        components["force_applicator"]["offset_dt"] / 2
    )
