# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Optimizers from a composed ``task.train.optimizer``:

`neurde/training/optimizer_factory.py`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from neurde.config.components.training import OptimizerConfig
from neurde.training.optimizer_factory import (
    build_optimizer,
    optimizer_supports_onecycle_momentum,
    partition_parameters_for_muon,
)
from pytest import mark, param
from tests.support import compose_case
from tests.support.cases import train_task


def _composed_optimizer(*overrides: str) -> OptimizerConfig:
    """The ``task.train.optimizer`` a ``train_closure`` compose of the case yields."""
    return train_task(
        compose_case("testing/minimal", overrides, task="train_closure")
    ).train.optimizer


def test_partition_sends_matrices_to_muon_and_vectors_to_adamw() -> None:
    muon_params, adamw_params = partition_parameters_for_muon(nn.Linear(4, 3))

    assert [p.ndim for p in muon_params] == [2]
    assert [p.ndim for p in adamw_params] == [1]


def test_onecycle_momentum_is_supported_by_adamw_and_not_by_muon() -> None:
    linear = nn.Linear(4, 3)
    adam = optim.AdamW(linear.parameters(), lr=1e-3)
    muon = build_optimizer(linear, OptimizerConfig(type="Muon", lr=0.02, adamw_lr=1e-3))

    assert optimizer_supports_onecycle_momentum(adam) is True
    assert optimizer_supports_onecycle_momentum(muon) is False


def test_adamw_is_built_from_torch() -> None:
    optimizer = build_optimizer(
        nn.Linear(4, 3), OptimizerConfig(type="AdamW", lr=1e-3, weight_decay=0.01)
    )

    assert isinstance(optimizer, optim.AdamW)


@mark.parametrize(
    "type_name",
    [param("Muon", id="canonical"), param("muon", id="lower-case")],
)
def test_muon_is_one_optimizer_over_a_matrix_group_and_a_vector_group(
    type_name: str,
) -> None:
    linear = nn.Linear(4, 3)
    optimizer = build_optimizer(
        linear,
        OptimizerConfig(type=type_name, lr=0.02, adamw_lr=1e-3, weight_decay=0.01),
    )
    before = linear.weight.detach().clone()
    linear(torch.randn(2, 4)).sum().backward()
    optimizer.step()

    assert type(optimizer).__name__ == "Muon"
    assert len(optimizer.param_groups) == 2
    assert not torch.equal(linear.weight, before)


def test_muon_over_a_module_without_vectors_has_one_group() -> None:
    linear = nn.Linear(4, 3, bias=False)
    optimizer = build_optimizer(linear, OptimizerConfig(type="Muon", lr=0.02))
    linear(torch.randn(2, 4)).sum().backward()
    optimizer.step()

    assert type(optimizer).__name__ == "Muon"
    assert len(optimizer.param_groups) == 1


def test_composed_muon_preset_builds_two_groups_without_onecycle_momentum() -> None:
    optimizer = build_optimizer(nn.Linear(4, 3), _composed_optimizer("optimizer=muon"))

    assert type(optimizer).__name__ == "Muon"
    assert len(optimizer.param_groups) == 2
    assert optimizer_supports_onecycle_momentum(optimizer) is False


def test_composed_lion_preset_builds_a_pytorch_optimizer() -> None:
    optimizer = build_optimizer(nn.Linear(4, 3), _composed_optimizer("optimizer=lion"))

    assert type(optimizer).__name__ == "Lion"


def test_an_arbitrary_pytorch_optimizer_is_built_by_type_name() -> None:
    optimizer = build_optimizer(
        nn.Linear(4, 3),
        OptimizerConfig(type="Lion", lr=1.0e-4, betas=[0.9, 0.99], weight_decay=0.0),
    )

    assert type(optimizer).__name__ == "Lion"
