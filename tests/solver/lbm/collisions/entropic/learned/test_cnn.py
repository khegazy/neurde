# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned stabilizer CNN (`neurde.solver.lbm.collisions.entropic.learned.cnn`) as `get_model`
builds it from a composed case: the scale it writes and the gradient it passes back.
"""

from __future__ import annotations

import torch
from neurde.solver.lbm.collisions.entropic.learned.cnn import CNN
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.5, 2.5


def small_cnn() -> CNN:
    torch.manual_seed(0)
    model = standalone_collision_for(
        CASE,
        *learned_entropic_overrides(
            "cnn",
            conv_filters=[-1, 4, 4],
            conv_kernels=3,
            mlp_widths=[4, 4, 1],
            alpha_min=ALPHA_MIN,
            alpha_max=ALPHA_MAX,
        ),
    )
    assert isinstance(model, CNN)
    return model


def test_the_first_conv_width_is_the_concatenated_input_channel_count() -> None:
    model = small_cnn()

    # F (9 populations) + density + velocity (2).
    assert model.conv_model.layers[0].in_channels == 12


def test_one_forward_writes_a_finite_scale_inside_the_configured_interval() -> None:
    model = small_cnn()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert "entropic_scale" in fields.mesoscopic


def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient() -> None:
    model = small_cnn()

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier((4, 4))
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert all(torch.isfinite(present(grad)).all() for grad in gradients.values())
    assert any(present(grad).abs().sum() > 0 for grad in gradients.values())
