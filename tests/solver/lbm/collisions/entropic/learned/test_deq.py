# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned DEQ stabilizer network
(`neurde.solver.lbm.collisions.entropic.learned.deq`) as `get_model` builds it from a
composed case: the fixed point it solves for the scale, how the iteration budget and
tolerance bound that solve, and the gradient it passes back through the implicit
layer."""

from __future__ import annotations

import torch
import torch.nn as nn
from neurde.solver.lbm.collisions.entropic.learned.deq import DEQ
from tests.support.assertions import narrow, present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.5, 2.5


def small_deq(**params: object) -> DEQ:
    torch.manual_seed(0)
    settings = {
        "layer_widths": [-1, 8, 1],
        "deq_max_iterations": 20,
        "deq_tol": 1e-2,
        "alpha_min": ALPHA_MIN,
        "alpha_max": ALPHA_MAX,
        **params,
    }
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("deq", **settings)
    )
    assert isinstance(model, DEQ)
    return model


def test_the_first_layer_takes_the_features_plus_alpha_and_the_two_hints() -> None:
    model = small_deq()

    # F (9) + density + velocity (2) + alpha, residual hint, Newton hint.
    assert (
        narrow(
            narrow(model.deq_func.update_net, nn.Sequential)[0], nn.GroupNorm
        ).num_channels
        == 15
    )


def test_one_forward_writes_a_finite_scale_inside_the_configured_interval() -> None:
    model = small_deq()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert fields.mesoscopic["h_pre"].shape == (1, 1, 4, 4)


def test_a_benign_state_converges_within_the_iteration_budget() -> None:
    model = small_deq(deq_max_iterations=20, deq_tol=1e-2)

    fields, _ = predicted_scale(model)
    info = fields.mesoscopic["deq_info"]

    assert info["nstep"].item() < 20
    assert info["abs_lowest"].item() < 1e-2


def test_the_iteration_budget_caps_a_solve_that_never_meets_its_tolerance() -> None:
    capped, _ = predicted_scale(small_deq(deq_max_iterations=3, deq_tol=0.0))

    assert capped.mesoscopic["deq_info"]["nstep"].item() == 3


def test_a_looser_tolerance_stops_the_solve_sooner() -> None:
    strict, _ = predicted_scale(small_deq(deq_max_iterations=10, deq_tol=0.0))
    loose, _ = predicted_scale(small_deq(deq_max_iterations=10, deq_tol=10.0))

    assert (
        loose.mesoscopic["deq_info"]["nstep"] < strict.mesoscopic["deq_info"]["nstep"]
    )


def test_solving_again_from_the_converged_scale_reproduces_it() -> None:
    """The previous scale is the warm start, and a converged scale is a fixed point."""
    model = small_deq(deq_tol=1e-2)
    fields = nonequilibrium_carrier()
    model(fields)
    first = fields.mesoscopic["entropic_scale"].clone()

    model(fields)

    torch.testing.assert_close(
        fields.mesoscopic["entropic_scale"], first, atol=1e-2, rtol=0.0
    )


def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient() -> None:
    model = small_deq()

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier()
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    # Spectral-normalised convolutions train their ``weight_orig``.
    assert "deq_func.update_net.1.weight_orig" in gradients
    assert all(grad is not None for grad in gradients.values())
    assert all(torch.isfinite(present(grad)).all() for grad in gradients.values())
    assert any(present(grad).abs().sum() > 0 for grad in gradients.values())
