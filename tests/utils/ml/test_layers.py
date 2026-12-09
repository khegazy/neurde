# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.utils.ml.layers`: `DenseNet` resolves a ``-1`` input width at build time and
builds eager Linear layers, and a method config resolves its ``-1`` layer widths."""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.learned_closure import MLPMethodConfig
from neurde.utils.ml.layers import (
    DenseNet,
    resolve_layer_widths,
    resolve_method_config_layer_widths,
)


def test_resolve_layer_widths_replaces_placeholder() -> None:
    assert resolve_layer_widths([-1, 64, 32, 1], 11) == [11, 64, 32, 1]


def test_dense_net_requires_input_dim_for_placeholder() -> None:
    with pytest.raises(ValueError, match="input_dim"):
        DenseNet(
            [-1, 8, 1],
            "relu",
            dtype=torch.float32,
            device=torch.device("cpu"),
        )


def test_dense_net_builds_eager_linear_stack() -> None:
    net = DenseNet(
        [-1, 8, 1],
        "relu",
        dtype=torch.float32,
        device=torch.device("cpu"),
        input_dim=5,
    )
    first = net.layers[0]
    assert isinstance(first, torch.nn.Linear)
    assert first.in_features == 5
    assert first.out_features == 8


def test_resolve_method_config_layer_widths() -> None:
    config = MLPMethodConfig(
        activation="relu", coeff_layers=[-1, 64, 8], basis_layers=[-1, 64, 8]
    )

    resolved = resolve_method_config_layer_widths(
        config, input_feature_channels=10, spatial_dim=2
    )

    assert isinstance(resolved, MLPMethodConfig)
    assert resolved.coeff_layers == [10, 64, 8]
    assert resolved.basis_layers == [2, 64, 8]
    assert config.coeff_layers == [-1, 64, 8]
