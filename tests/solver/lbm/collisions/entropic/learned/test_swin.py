# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned stabilizer Swin transformer
(`neurde.solver.lbm.collisions.entropic.learned.swin`) as `get_model` builds it from a
composed case: the scale it writes, the gradient it passes back, how it treats a grid
its window does not divide, and the configurations it refuses."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.solver.lbm.collisions.entropic.learned.swin import Swin
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.5, 2.5

SMALL = {
    "embed_dim": 8,
    "depth": 2,
    "num_heads": 2,
    "window_size": 2,
    "mlp_ratio": 2.0,
    "dropout": 0.0,
    "alpha_min": ALPHA_MIN,
    "alpha_max": ALPHA_MAX,
}


def small_swin(grid: tuple[int, int] = (4, 4), **params: Any) -> Swin:
    torch.manual_seed(0)
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("swin", **{**SMALL, **params}), grid=grid
    )
    assert isinstance(model, Swin)
    return model


def test_the_swin_is_built_as_the_registered_class_with_the_configured_window() -> None:
    model = small_swin()

    assert model.window_size == 2
    assert model.shift_size == 1


def test_one_forward_writes_a_finite_scale_inside_the_configured_interval() -> None:
    model = small_swin()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert "entropic_scale" in fields.mesoscopic


def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient() -> None:
    model = small_swin()

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier((4, 4))
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert all(torch.isfinite(present(grad)).all() for grad in gradients.values())
    assert any(present(grad).abs().sum() > 0 for grad in gradients.values())


def test_a_grid_the_window_does_not_divide_is_padded_not_refused() -> None:
    """The window pads the feature map to a multiple and crops it back, so the scale has
    the grid's own shape."""
    model = small_swin((6, 6), window_size=4)

    _, scale = predicted_scale(model, (6, 6))

    assert scale.shape == (1, 1, 6, 6)
    assert torch.isfinite(scale).all()


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"num_heads": 3}, "embed_dim .* must be divisible by num_heads"),
        ({"window_size": 1}, "window_size must be >= 2"),
        ({"depth": 0}, "depth must be >= 1"),
    ],
    ids=["heads-do-not-divide-width", "window-too-small", "no-blocks"],
)
def test_an_unbuildable_configuration_is_refused_by_name(
    params: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        small_swin(**params)
