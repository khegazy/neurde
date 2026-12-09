# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training on augmented samples: the train split's loader hands the trainer samples moved by
a symmetry of the case, and the validation split's never are.
"""

from __future__ import annotations

from pathlib import Path

import torch
from neurde.data.rollout.dataset import NeurdeDataset
from tests.support.training import accumulate_gradients, trainer_for

PERIODIC = "doubly_periodic/shear_layer"


def test_a_stabilizer_model_trains_on_augmented_samples_and_validates_on_plain_ones(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        PERIODIC,
        "augmentation=geometric",
        "model=stabilizer_mlp",
        task="train_collision",
        steps=80,
        batch_size=2,
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    loss = accumulate_gradients(trainer, model, sample)

    train, valid = trainer.train_loader.dataset, trainer.eval_dataset("valid")
    assert isinstance(train, NeurdeDataset) and train.transform is not None
    assert isinstance(valid, NeurdeDataset) and valid.transform is None
    assert loss > 0
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(g).all()) for g in gradients)


def test_a_solver_trains_on_augmented_rollout_windows(tmp_path: Path) -> None:
    """A temporal sample's targets carry a time axis between channels and space, which
    the moves leave where it is."""
    trainer, model = trainer_for(
        PERIODIC,
        "augmentation=geometric",
        "optimizer.lr=1e-6",
        task="train_solver",
        steps=40,
        pred_length=2,
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    loss = accumulate_gradients(trainer, model, sample)

    train = trainer.train_loader.dataset
    assert isinstance(train, NeurdeDataset) and train.transform is not None
    assert sample.target.observables["density"].ndim == 5
    assert loss >= 0
    assert all(
        bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )
