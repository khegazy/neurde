# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned stabilizer U-Net (`neurde.solver.lbm.collisions.entropic.learned.unet`) as
`get_model` builds it from a composed case: the scale it writes, the gradient it passes
back, and the skip-connection path for a grid the pooling does not halve evenly."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.collisions.entropic.learned.unet import UNet
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.5, 2.5


def small_unet(*features: int) -> UNet:
    torch.manual_seed(0)
    model = standalone_collision_for(
        CASE,
        *learned_entropic_overrides(
            "unet",
            features=list(features),
            alpha_min=ALPHA_MIN,
            alpha_max=ALPHA_MAX,
        ),
        grid=(8, 8),
    )
    assert isinstance(model, UNet)
    return model


def test_the_unet_is_built_as_the_registered_class_with_the_configured_depth() -> None:
    model = small_unet(4, 8)

    assert model.features == [4, 8]
    # F (9 populations) + density + velocity (2).
    assert model.in_channels == 12
    assert len(model.downs) == 2
    assert model.bottleneck.conv1.out_channels == 16


def test_one_forward_writes_a_finite_scale_inside_the_configured_interval() -> None:
    model = small_unet(4)

    fields, scale = predicted_scale(model, (8, 8))

    assert scale.shape == (1, 1, 8, 8)
    assert scale.dtype == torch.float64
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert "entropic_scale" in fields.mesoscopic


def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient() -> None:
    model = small_unet(4, 8)

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier((8, 8))
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert all(torch.isfinite(present(grad)).all() for grad in gradients.values())
    assert any(present(grad).abs().sum() > 0 for grad in gradients.values())


@pytest.mark.parametrize("grid", [(6, 6), (5, 5)])
def test_a_grid_the_pooling_does_not_halve_evenly_still_gets_a_full_size_scale(
    grid: tuple[int, int],
) -> None:
    """On 5x5 the up-convolution returns 4x4 against a 5x5 skip; the decoder
    interpolates it back instead of failing the concatenation."""
    model = small_unet(4)

    _, scale = predicted_scale(model, grid)

    assert scale.shape == (1, 1, *grid)
    assert torch.isfinite(scale).all()
