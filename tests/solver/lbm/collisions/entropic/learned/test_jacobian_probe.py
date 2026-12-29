# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Jacobian probe each DEQ collision leaves in ``deq_info``
(`neurde.solver.lbm.collisions.entropic.learned.deq_jac`): it is not evaluated by the
forward, it measures the network's map and not the damped step the solver iterates, and
a backward pass through it reaches the map's weights and not the solve."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter

import pytest
import torch
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.learned.deq_jac import JACOBIAN_KEY
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for

CASE = "testing/minimal_entropic"
SMALL = {"hidden_dim": 8, "num_layers": 3}

# type -> (the architecture's own settings, where its map's network sits on the model)
MODELS: dict[str, tuple[dict[str, object], str]] = {
    "deq": (
        {"layer_widths": [-1, 8, 1], "deq_max_iterations": 20, "deq_tol": 1e-2},
        "deq_func.update_net",
    ),
    "entropy_root_deq": ({**SMALL, "deq_max_iterations": 6}, "update_block.net"),
    "native_deq": (SMALL, "update_block"),
    "paper_entropy_root_deq": ({**SMALL, "deq_max_iterations": 6}, "update_block.net"),
}


def build(
    kind: str, *, seed: int = 0, **extra: object
) -> tuple[LearnedCollision[LearnedEntropicBGKCollision], torch.nn.Module]:
    torch.manual_seed(seed)
    settings, path = MODELS[kind]
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides(kind, **{**settings, **extra})
    )
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    network = attrgetter(path)(model)
    assert isinstance(network, torch.nn.Module)
    return model, network


def probe_of(
    model: LearnedCollision[LearnedEntropicBGKCollision],
) -> dict[str, Callable[[], torch.Tensor]]:
    fields = nonequilibrium_carrier()
    model(fields)
    return fields.mesoscopic["deq_info"]


@pytest.mark.parametrize("kind", MODELS)
def test_a_forward_leaves_a_probe_and_evaluates_no_jacobian(kind: str) -> None:
    model, network = build(kind)
    calls: list[int] = []
    network.register_forward_hook(lambda *_: calls.append(1))

    info = probe_of(model)
    solved = len(calls)
    value = info[JACOBIAN_KEY]()

    assert solved > 0
    assert len(calls) == solved + 1
    assert value.shape == ()
    assert torch.isfinite(value)


@pytest.mark.parametrize("kind", MODELS)
def test_a_backward_pass_through_the_probe_reaches_the_map_and_not_the_solve(
    kind: str,
) -> None:
    model, network = build(kind)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    info = probe_of(model)

    info[JACOBIAN_KEY]().backward()

    gradients = [p.grad for p in network.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(present(grad)).all() for grad in gradients)
    assert any(grad.abs().sum() > 0 for grad in gradients)
    assert "adjoint_nstep" not in info


@pytest.mark.parametrize(
    "kind", ["entropy_root_deq", "native_deq", "paper_entropy_root_deq"]
)
def test_the_penalty_trains_the_encoder_that_feeds_the_map(kind: str) -> None:
    """The injection is part of the map the probe differentiates: through a smooth
    activation the penalty reaches the encoder's weights as it reaches the update
    network's (through ``relu`` the Jacobian is piecewise constant in the injection, and
    the encoder's gradient is zero)."""
    model, network = build(kind, activation="gelu")
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    inside = {id(p) for p in network.parameters()}
    outside = [p for p in model.parameters() if id(p) not in inside]
    info = probe_of(model)

    info[JACOBIAN_KEY]().backward()

    assert outside
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in outside)


@pytest.mark.parametrize("kind", [kind for kind in MODELS if kind != "deq"])
def test_a_map_that_ignores_its_state_has_no_jacobian_penalty(kind: str) -> None:
    """
    The penalty is that of the network's map. A network that gives the same output.

    whatever the state is has none, though the step the solver iterates, which averages
    the state with the network's output, still has the Jacobian ``(1 - λ) I``. (The
    ``deq`` network is spectrally normalised: its weights cannot be zero.)
    """
    model, network = build(kind)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()

    info = probe_of(model)

    assert info[JACOBIAN_KEY]() == 0.0


@pytest.mark.parametrize("kind", MODELS)
def test_a_probe_called_under_no_grad_is_a_plain_value(kind: str) -> None:
    model, network = build(kind)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    info = probe_of(model)

    with torch.no_grad():
        value = info[JACOBIAN_KEY]()

    assert not value.requires_grad
    assert value > 0
