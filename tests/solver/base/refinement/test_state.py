# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The patch's carrier as a checkpointed component
(`neurde/solver/base/refinement/state.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.checkpoints.simulation import (
    load_simulation_checkpoint,
    save_simulation_checkpoint,
)
from neurde.solver.base.protocols import ComponentState
from neurde.solver.base.refinement.state import PatchState
from tests.support.lbm_amr import lbm_levels


@pytest.fixture(scope="module")
def built():
    return lbm_levels()


def test_the_state_is_a_component_a_checkpoint_can_carry() -> None:
    assert issubclass(PatchState, ComponentState)


def test_a_patch_the_rollout_has_not_seeded_carries_nothing(built) -> None:
    state = PatchState(built.fine)

    assert state.checkpoint_state() is None


def test_a_patch_survives_a_checkpoint(built, tmp_path: Path) -> None:
    state = PatchState(built.fine)
    state.fields = built.fine_fields
    path = tmp_path / "simulation_checkpoint_step-1.pt"

    save_simulation_checkpoint(
        path,
        built.coarse_fields,
        states={"components": {"patch": state.checkpoint_state()}},
        completed_sim_steps_global=1,
        segment_pred_length=1,
        total_pred_length=1,
    )
    saved = load_simulation_checkpoint(path, torch.device("cpu"))
    resumed = PatchState(built.fine)
    resumed.load_checkpoint_state(saved.get("states", {})["components"]["patch"])

    assert resumed.fields is not None
    assert set(resumed.fields.dists) == set(built.fine_fields.dists)
    for label, population in built.fine_fields.dists.items():
        torch.testing.assert_close(
            resumed.fields.dists[label], population, rtol=0.0, atol=0.0
        )
    for name, value in built.fine_fields.observables.items():
        torch.testing.assert_close(
            torch.as_tensor(resumed.fields.observables[name]),
            torch.as_tensor(value),
            rtol=0.0,
            atol=0.0,
        )


def test_a_rollout_that_is_not_a_resume_drops_the_patch(built) -> None:
    state = PatchState(built.fine)
    state.fields = built.fine_fields

    state.reset_state()

    assert state.fields is None
    assert state.checkpoint_state() is None


def test_a_refined_run_is_not_cut_to_a_sub_domain(built) -> None:
    state = PatchState(built.fine)
    state.fields = built.fine_fields

    state.localize_state(lambda tensor: tensor[..., :1])

    assert state.fields is not None
    assert state.fields.dists["F"].shape == built.fine_fields.dists["F"].shape
