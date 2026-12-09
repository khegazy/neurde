# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Jacobian probe of a DEQ stabilizer: `neurde/solver/lbm/collisions/entropic/learned/deq_jac.py`."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.collisions.entropic.learned.deq_jac import (
    JACOBIAN_KEY,
    attach_jacobian_probe,
)
from torch import nn


def _linear_map(width: int = 6) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(width, width, dtype=torch.float64)


def test_the_mean_of_the_probes_is_the_frobenius_norm_of_the_jacobian_per_cell() -> (
    None
):
    """``E ||J v||^2 / d = ||J||_F^2 / d``: for a linear map J is its matrix."""
    layer = _linear_map()
    z = torch.zeros(1, 6, dtype=torch.float64)
    probe = attach_jacobian_probe(None, lambda: layer, z)[JACOBIAN_KEY]

    mean = torch.stack([probe() for _ in range(4000)]).mean()

    exact = layer.weight.square().sum() / z.numel()
    torch.testing.assert_close(mean, exact, rtol=0.05, atol=0.0)


def test_a_backward_pass_through_a_probe_reaches_the_weights_of_the_map() -> None:
    layer = _linear_map()
    z = torch.zeros(1, 6, dtype=torch.float64)
    probe = attach_jacobian_probe(None, lambda: layer, z)[JACOBIAN_KEY]

    probe().backward()

    assert layer.weight.grad is not None
    assert layer.weight.grad.abs().sum() > 0
    assert layer.bias.grad is None or layer.bias.grad.abs().sum() == 0


def test_a_probe_called_without_a_graph_is_a_plain_value() -> None:
    layer = _linear_map()
    z = torch.zeros(1, 6, dtype=torch.float64)
    probe = attach_jacobian_probe(None, lambda: layer, z)[JACOBIAN_KEY]

    with torch.no_grad():
        value = probe()

    assert value.shape == ()
    assert not value.requires_grad
    assert value > 0


def test_attaching_a_probe_evaluates_no_map_and_each_call_evaluates_it_once() -> None:
    layer = _linear_map()
    evaluations = []
    layer.register_forward_hook(lambda *_: evaluations.append(1))
    z = torch.zeros(1, 6, dtype=torch.float64)

    probe = attach_jacobian_probe(None, lambda: layer, z)[JACOBIAN_KEY]
    assert evaluations == []

    probe()
    assert len(evaluations) == 1
    probe()
    assert len(evaluations) == 2


def test_the_map_is_built_when_the_probe_is_called() -> None:
    """The hints of a model are computed at the fixed point on the step that asks."""
    built = []

    def held_map():
        built.append(1)
        return _linear_map()

    z = torch.zeros(1, 6, dtype=torch.float64)
    probe = attach_jacobian_probe(None, held_map, z)[JACOBIAN_KEY]
    assert built == []

    probe()

    assert built == [1]


def test_the_report_of_a_solve_is_kept_and_added_to_in_place() -> None:
    z = torch.zeros(1, 6, dtype=torch.float64)
    info = {"nstep": torch.tensor([3])}

    report = attach_jacobian_probe(info, _linear_map, z)

    assert report is info
    assert set(report) == {"nstep", JACOBIAN_KEY}


@pytest.mark.parametrize("state_requires_grad", [False, True])
def test_the_probe_differentiates_at_the_value_of_the_state_not_through_it(
    state_requires_grad: bool,
) -> None:
    """The fixed point is a solver output: the penalty is a gradient of the map's
    weights, not of the solve that produced the state."""
    layer = _linear_map()
    z = torch.zeros(1, 6, dtype=torch.float64, requires_grad=state_requires_grad)
    probe = attach_jacobian_probe(None, lambda: layer, z)[JACOBIAN_KEY]

    probe().backward()

    assert z.grad is None
