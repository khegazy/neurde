# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned stabilizer vision transformer
(`neurde.solver.lbm.collisions.entropic.learned.vit`) as `get_model` builds it from a composed
case: the scale it writes, the gradient it passes back, and the grids its patch size
does not divide."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.collisions.entropic.learned.vit import ViT
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
SCALE_MIN, SCALE_MAX = 1.5, 2.5

SMALL = {
    "patch_size": 2,
    "embed_dim": 8,
    "depth": 1,
    "num_heads": 2,
    "mlp_dim": 16,
    "dropout": 0.0,
    "alpha_min": SCALE_MIN,
    "alpha_max": SCALE_MAX,
}


def small_vit(grid: tuple[int, int] = (4, 4), **params: object) -> ViT:
    torch.manual_seed(0)
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("vit", **{**SMALL, **params}), grid=grid
    )
    assert isinstance(model, ViT)
    return model


def test_the_vit_is_built_as_the_registered_class_with_the_configured_patch() -> None:
    model = small_vit()

    assert model.patch_size == 2
    assert (model.chart.alpha_min, model.chart.alpha_max) == (SCALE_MIN, SCALE_MAX)


def test_one_forward_writes_a_finite_scale_inside_the_configured_range() -> None:
    model = small_vit()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert SCALE_MIN <= scale.min() <= scale.max() <= SCALE_MAX
    assert "entropic_scale" in fields.mesoscopic


def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient() -> None:
    model = small_vit()

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier((4, 4))
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert all(torch.isfinite(present(grad)).all() for grad in gradients.values())
    assert any(present(grad).abs().sum() > 0 for grad in gradients.values())


def test_a_width_the_heads_do_not_divide_is_refused() -> None:
    with pytest.raises(AssertionError, match="embed_dim must be divisible"):
        small_vit(num_heads=3)


@pytest.mark.parametrize(
    ("grid", "patch_size"), [((4, 4), 3), ((6, 6), 4)], ids=["3-on-4", "4-on-6"]
)
def test_a_grid_the_patch_does_not_divide_is_refused_with_a_clear_error(
    grid: tuple[int, int], patch_size: int
) -> None:
    with pytest.raises(ValueError, match="patch_size"):
        predicted_scale(small_vit(grid, patch_size=patch_size), grid)
