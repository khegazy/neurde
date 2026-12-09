# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A block surrogate trains only on pairs a block of solver steps apart.

A ``block_size=k`` surrogate maps a state ``k`` solver steps ahead and advances the clock
by ``k`` per prediction, so a batch pairing frames any other number of steps apart would
fit a different map under the same label. Compose gives the dataset that spacing
(`neurde/data/dataset_kwargs.py`); it samples only the pairs that span it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.training.train import TrainerClass
from tests.support.rollout_files import IOOverrides
from tests.support.training import trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

BLOCK = (
    "surrogate=block_cnn",
    "++surrogate.dists=[F]",
    "++surrogate.observables=[]",
    "++surrogate.block_size=3",
    "++surrogate.hidden_channels=4",
    "++surrogate.n_layers=1",
    "++task.train.dataset.n_targets=1",
    "++task.train.dataset.pred_length=1",
)


def block_trainer(
    tmp_path: Path, rollout_io: IOOverrides | None = None
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    return trainer_for(
        "testing/minimal",
        *BLOCK,
        task="train_surrogate",
        tmp_path=tmp_path,
        steps=40,
        grid=(4, 4),
        rollout_io=rollout_io,
    )


def test_a_block_surrogate_samples_only_the_pairs_a_block_apart(tmp_path: Path) -> None:
    """Steps 1, 3, 6, ..., 39, 40 are recorded: the pairs (1, 3) and (39, 40) are not a
    block apart and are left out."""
    trainer, _ = block_trainer(tmp_path, rollout_io={"save_every_n": 3})

    dataset = trainer.train_loader.dataset
    assert isinstance(dataset, NeurdeDataset)
    steps = dataset.recorded_steps
    spans = steps[dataset.frames + 1] - steps[dataset.frames]

    assert steps[:3].tolist() == [1, 3, 6]
    assert steps[-2:].tolist() == [39, 40]
    assert len(dataset.frames) > 0
    assert set(spans.tolist()) == {3}


def test_a_block_surrogate_trains_on_the_pairs_it_is_given(tmp_path: Path) -> None:
    trainer, model = block_trainer(tmp_path, rollout_io={"save_every_n": 3})

    trainer.train(model=model)

    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_a_block_surrogate_refuses_a_rollout_with_no_pair_a_block_apart(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"3 solver steps ahead.*io.save_every_n=3"):
        block_trainer(tmp_path)
