# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ELBM entropy root (`neurde.solver.lbm.collisions.entropic.numeric.entropy_root`):

one Newton step on the over- relaxation parameter and the cases where it must refuse to
move.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext

import pytest
import torch
from neurde.kinetic.entropy import entropy_h
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    calculate_entropy_alpha,
    entropy_newton_step,
    entropy_population_domain_invalid,
)
from neurde.utils.compile import compile_scope
from neurde.utils.newton.direction import scalar_newton_direction
from neurde.utils.tensor import dtype_tiny
from tests.support.physics import lattice
from torch.utils._python_dispatch import TorchDispatchMode

_FLOOR = dtype_tiny(torch.float64)


def _three_population_state() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Populations, equilibrium, weights and ``alpha = 1.8`` of a one-cell Q = 3
    state."""
    f = torch.tensor([[[0.4]], [[0.35]], [[0.25]]], dtype=torch.float64).unsqueeze(0)
    f_eq = torch.tensor([[[0.34]], [[0.33]], [[0.33]]], dtype=torch.float64).unsqueeze(
        0
    )
    weights = torch.tensor([0.4, 0.3, 0.3], dtype=torch.float64)
    alpha = torch.full((1, 1, 1, 1), 1.8, dtype=torch.float64)
    return f, f_eq, weights, alpha


def test_entropy_newton_step_matches_scalar_root_update() -> None:
    f, f_eq, weights, alpha = _three_population_state()
    machine_eps = torch.finfo(f.dtype).eps
    H_f = entropy_h(f, weights)

    H_alpha, derivative = calculate_entropy_alpha(f, f_eq, weights, alpha)
    residual = H_f - H_alpha
    residual = torch.where(
        residual.abs() < machine_eps,
        torch.zeros_like(residual),
        residual,
    )
    direction, _ = scalar_newton_direction(
        residual, -derivative, derivative_floor=machine_eps
    )

    actual, stats = entropy_newton_step(
        f,
        f_eq,
        weights,
        alpha,
        H_f,
        return_stats=True,
        derivative_floor=machine_eps,
        floor=_FLOOR,
    )
    torch.testing.assert_close(actual, alpha - direction)
    H_next, _ = calculate_entropy_alpha(f, f_eq, weights, actual)
    residual_next = torch.abs(H_f - H_next)
    residual_next = torch.where(
        residual_next < machine_eps,
        torch.zeros_like(residual_next),
        residual_next,
    )
    torch.testing.assert_close(stats["residual_abs"], residual_next)


def test_entropy_newton_step_refuses_flat_derivative_with_residual() -> None:
    """Singular H' with unfinished G must not take a floored Newton step."""
    f, f_eq, weights, alpha = _three_population_state()
    H_f = entropy_h(f, weights)

    # Force a flat derivative path by using a huge floor relative to |Gp|.
    alpha_next, stats = entropy_newton_step(
        f,
        f_eq,
        weights,
        alpha,
        H_f,
        return_stats=True,
        derivative_floor=1e6,
        floor=_FLOOR,
    )
    assert stats["used_fallback_mask"].all()
    assert stats["refused_step_mask"].all()
    torch.testing.assert_close(alpha_next, alpha)


def test_entropy_newton_step_refuses_negative_mirror_population() -> None:
    """Α past positivity leaves the log-entropy domain; do not soft-step."""
    f = torch.tensor([[[0.5]], [[0.25]], [[0.25]]], dtype=torch.float64).unsqueeze(0)
    f_eq = torch.tensor([[[0.1]], [[0.45]], [[0.45]]], dtype=torch.float64).unsqueeze(0)
    weights = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64)
    # Large α ⇒ f + α(f_eq-f) negative on the first channel.
    alpha = torch.full((1, 1, 1, 1), 5.0, dtype=torch.float64)
    machine_eps = torch.finfo(f.dtype).eps
    assert entropy_population_domain_invalid(f, f_eq, alpha, floor=_FLOOR).all()
    H_f = entropy_h(f, weights)
    alpha_next, stats = entropy_newton_step(
        f,
        f_eq,
        weights,
        alpha,
        H_f,
        return_stats=True,
        derivative_floor=machine_eps,
        floor=_FLOOR,
    )
    assert stats["domain_invalid_mask"].all()
    assert stats["refused_step_mask"].all()
    assert torch.isinf(stats["residual_abs"]).all()
    torch.testing.assert_close(alpha_next, alpha)


class _LogChannels(TorchDispatchMode):
    """The channel count of every ``log`` taken over a field of cells."""

    def __init__(self) -> None:
        super().__init__()
        self.channels: set[int] = set()

    def __torch_dispatch__(  # noqa: ANN204
        self,
        func: Callable[..., torch.Tensor],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.log.default and out.shape[2] > 1:
            self.channels.add(out.shape[1])
        return out


@pytest.mark.parametrize(
    ("tracked", "grad_mode", "compiled", "channels"),
    [
        (False, True, False, {1}),
        (True, True, False, {9}),
        (True, False, False, {1}),
        (False, True, True, {9}),
    ],
    ids=["eager-untracked", "graph-recorded", "tracked-under-no_grad", "compiled"],
)
def test_the_populations_are_summed_by_channel_unless_fused_or_a_graph_is_recorded(
    tracked: bool, grad_mode: bool, compiled: bool, channels: set[int]
) -> None:
    """Nothing the size of ``(B, Q, *cells)`` is made by a plain eager sum over the
    populations (a large brick would not fit), and the whole population is summed at
    once where the sum is fused or the graph keeps the same tensors anyway."""
    d2q9 = lattice("D2Q9")
    torch.manual_seed(0)
    F = (0.1 + torch.rand(2, 9, 3, 3, dtype=torch.float64)).requires_grad_(tracked)
    F_eq = 0.1 + torch.rand(2, 9, 3, 3, dtype=torch.float64)
    alpha = torch.full((2, 1, 3, 3), 1.9, dtype=torch.float64)
    weights = d2q9.weights(torch.full((2, 1, 3, 3), 1.0 / 3.0, dtype=torch.float64))

    for call in (
        lambda: entropy_h(F, weights),
        lambda: calculate_entropy_alpha(F, F_eq, weights, alpha),
    ):
        with (
            compile_scope(True) if compiled else nullcontext(),
            torch.set_grad_enabled(grad_mode),
            _LogChannels() as log,
        ):
            call()
        assert log.channels == channels
