# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A network surrogate trains in each formulation: direct or residual, with and without a window.

The formulation (`neurde/solver/surrogate/network.py`) is shared by the architectures, so
the choice of ``output`` and ``history`` is a config switch on every one of them. The
tests train a few steps and read the gradients that the choice leaves on the network.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.data.rollout.dataset import NeurdeDataset
from tests.support.training import accumulate_gradients, trainer_for

SMALL = {
    "fno": (
        "++surrogate.n_modes=2",
        "++surrogate.hidden_channels=4",
        "++surrogate.n_layers=1",
    ),
    "block_cnn": (
        "++surrogate.dists=[]",
        "++surrogate.observables=[density,velocity]",
        "++surrogate.block_size=1",
        "++surrogate.hidden_channels=4",
        "++surrogate.n_layers=1",
    ),
}


@pytest.mark.parametrize("output", ["direct", "residual"])
@pytest.mark.parametrize("model", ["fno", "block_cnn"])
def test_a_network_surrogate_trains_in_either_output(
    tmp_path: Path, model: str, output: str
) -> None:
    trainer, net = trainer_for(
        "testing/minimal_compressible",
        f"surrogate={model}",
        *SMALL[model],
        f"++surrogate.output={output}",
        task="train_surrogate",
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    net.zero_grad()
    loss = accumulate_gradients(trainer, net, sample)

    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    assert loss == loss
    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)
    assert any(bool(g.abs().sum() > 0) for g in gradients)


@pytest.mark.parametrize("model", ["fno", "block_cnn"])
def test_a_network_surrogate_trains_on_a_window_and_corrects_its_extrapolation(
    tmp_path: Path, model: str
) -> None:
    trainer, net = trainer_for(
        "testing/minimal_compressible",
        f"surrogate={model}",
        *SMALL[model],
        "++surrogate.output=residual",
        "++surrogate.history=2",
        "++surrogate.extrapolation_order=1",
        "++surrogate.history_input=differences",
        task="train_surrogate",
        tmp_path=tmp_path,
    )
    dataset = trainer.train_loader.dataset
    assert isinstance(dataset, NeurdeDataset)
    assert dataset.input_history == 2
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    net.zero_grad()
    accumulate_gradients(trainer, net, sample)

    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    assert gradients
    assert any(bool(g.abs().sum() > 0) for g in gradients)
