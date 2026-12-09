# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The stabilizer the entropic learned closure pipeline trains is the one the paper describes:
the layers of its Table 3 have the counts of its Table 4, and it reads Algorithm 1's inputs."""

from __future__ import annotations

from pathlib import Path

import torch
from neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq import (
    PaperEntropyRootDEQ,
    PaperFeatureEncoder,
    PaperUpdateBlock,
)
from tests.support.training import trainer_for
from torch import nn

TABLE_4_ENCODER = 45_056
"""Two 3x3 convolutions, 14 -> 64 -> 64."""
TABLE_4_UPDATE_BLOCK = 131_585
"""3x3 68 -> 64, 2 x 3x3 64 -> 64, 3x3 64 -> 32, 1x1 32 -> 1."""
CPU = torch.device("cpu")


def _convolution_parameters(module: nn.Module) -> int:
    return sum(
        p.numel()
        for layer in module.modules()
        if isinstance(layer, nn.Conv2d)
        for p in layer.parameters()
    )


def test_the_convolutions_of_the_encoder_and_the_update_block_have_the_counts_of_table_4() -> (
    None
):
    encoder = PaperFeatureEncoder(
        14, 64, 2, dtype=torch.float64, device=CPU, activation_cls=nn.ReLU
    )
    update = PaperUpdateBlock(
        64, 2, dtype=torch.float64, device=CPU, activation_cls=nn.ReLU, num_layers=5
    )

    assert _convolution_parameters(encoder) == TABLE_4_ENCODER
    assert _convolution_parameters(update) == TABLE_4_UPDATE_BLOCK


def test_the_pipeline_model_reads_the_inputs_of_algorithm_1(tmp_path: Path) -> None:
    _, model = trainer_for(
        "doubly_periodic/shear_layer",
        "model=stabilizer_paper_entropy_root_deq",
        "case.discretization.spatial.grid=[16,16]",
        "case.discretization.temporal.grid=60",
        task="train_collision",
        tmp_path=tmp_path,
    )

    assert isinstance(model, PaperEntropyRootDEQ)
    # F and F_eq (9 populations each), density, velocity (2) and vorticity.
    assert model.input_feature_channels() == 22
    assert _convolution_parameters(model.update_block) == TABLE_4_UPDATE_BLOCK
    assert model.model_config.residual_hint_gain == 1e10
    assert model.model_config.newton_hint_gain == 1e3
