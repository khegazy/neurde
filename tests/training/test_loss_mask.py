# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The fluid cells a loss counts: `neurde/training/loss_mask.py`."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from neurde.data.sample import SupervisedSample
from neurde.simulation.access import solver_of
from neurde.training.loss_mask import loss_mask_for_step
from tests.support.training import trainer_for


@pytest.fixture(scope="module")
def cylinder(tmp_path_factory: pytest.TempPathFactory):
    """A cylinder solver, its first batch, and the solver's own fluid mask."""
    trainer, model = trainer_for(
        "flow_around_objects/cylinder",
        task="train_solver",
        pred_length=3,
        steps=24,
        grid=(32, 16),
        tmp_path=tmp_path_factory.mktemp("mask"),
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    live = solver_of(model).bulk_mask
    assert live is not None
    return model, sample, live


def _recorded(
    live: torch.Tensor, *, steps: int, dropped: tuple[int, int]
) -> torch.Tensor:
    """A recorded mask over *steps* time slots that counts every cell, the live solid
    ones too, but for one fluid cell."""
    recorded = torch.ones_like(live).expand(-1, -1, steps, -1, -1).clone()
    assert recorded[0, 0, 0, *dropped]
    recorded[0, 0, :, *dropped] = False
    return recorded


def _with_obstacles(
    sample: SupervisedSample,
    *,
    target: dict[str, torch.Tensor],
    input_: dict[str, torch.Tensor],
) -> SupervisedSample:
    return replace(
        sample,
        target=replace(sample.target, obstacles=target),
        input=replace(sample.input, obstacles=input_),
    )


def _a_fluid_cell(live: torch.Tensor) -> tuple[int, int]:
    x, y = live[0, 0, 0].nonzero()[0].tolist()
    return x, y


def test_without_a_recorded_mask_the_solvers_is_the_loss_mask(cylinder) -> None:
    model, sample, live = cylinder

    assert loss_mask_for_step(model, sample) is live


def test_a_recorded_mask_is_cut_by_the_solvers(cylinder) -> None:
    model, sample, live = cylinder
    dropped = _a_fluid_cell(live)
    recorded = _recorded(live, steps=3, dropped=dropped)
    moving = _with_obstacles(sample, target={"fluid_mask": recorded}, input_={})

    mask = loss_mask_for_step(model, moving)

    assert mask is not None
    assert mask.sum() == 3 * live.sum() - 3
    assert not mask[0, 0, :, *dropped].any()
    assert torch.equal(mask & live, mask)


def test_the_recorded_mask_of_the_input_stands_in_for_the_targets(cylinder) -> None:
    model, sample, live = cylinder
    dropped = _a_fluid_cell(live)
    recorded = _recorded(live, steps=1, dropped=dropped)
    moving = _with_obstacles(sample, target={}, input_={"fluid_mask": recorded})

    mask = loss_mask_for_step(model, moving)

    assert mask is not None
    assert not mask[0, 0, :, *dropped].any()
    assert mask.sum() == live.sum() - 1


def test_a_recorded_mask_stored_as_numbers_counts_the_cells_above_one_half(
    cylinder,
) -> None:
    model, sample, live = cylinder
    recorded = live.expand(-1, -1, 3, -1, -1).to(torch.float64) * 0.9
    moving = _with_obstacles(sample, target={"fluid_mask": recorded}, input_={})

    mask = loss_mask_for_step(model, moving)

    assert mask is not None
    assert mask.dtype == torch.bool
    assert mask.sum() == live.sum() * 3
