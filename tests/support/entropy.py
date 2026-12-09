# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ELBM entropy root the long way: the oracle the fused one is held to.

The positivity projection tests every halving of the trial ``alpha`` against the
populations (a pass over them each), and the Newton iteration reads whether it is done
after each iteration. No chunks, no per-cell window.
"""

from __future__ import annotations

import torch
from neurde.constants import ELBM_BGK_ALPHA
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    elbm_alpha_min,
    entropy_population_domain_invalid,
)
from neurde.utils.tensor import dtype_eps, dtype_tiny

Tensor = torch.Tensor


def reference_projection(
    f: Tensor,
    f_eq: Tensor,
    alpha_prop: Tensor,
    *,
    alpha_ref: Tensor,
    floor: float,
    n_backtrack: int = 16,
) -> tuple[Tensor, Tensor]:
    """``(alpha, projected)``: halve toward the reference while the mirror has a
    negative population, then fall back to it."""
    alpha_min = alpha_prop.new_full((), elbm_alpha_min(dtype_eps(f)))
    bgk = alpha_prop.new_full((), ELBM_BGK_ALPHA)

    def finite(alpha: Tensor) -> Tensor:
        return torch.where(torch.isfinite(alpha), alpha, bgk.expand_as(alpha))

    candidate = finite(torch.where(alpha_prop <= alpha_min, bgk, alpha_prop))
    ref = finite(alpha_ref)
    alpha = candidate
    for _ in range(n_backtrack):
        bad = entropy_population_domain_invalid(f, f_eq, alpha, floor=floor)
        alpha = torch.where(bad, 0.5 * (alpha + ref), alpha)
    still_bad = entropy_population_domain_invalid(f, f_eq, alpha, floor=floor)
    alpha = torch.where(still_bad, ref, alpha)
    return alpha, still_bad | ~torch.isclose(alpha, candidate)


def reference_entropy_alpha(
    f: Tensor,
    f_eq: Tensor,
    weights: Tensor,
    *,
    s2_series_max: float,
    max_iterations: int,
    tolerance: float,
    floor: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(alpha, converged, iterations, projected)`` of the solve, one Newton iteration
    at a time."""
    tiny = dtype_tiny(f)
    eps = dtype_eps(f)
    log_w = torch.log(weights).view(1, -1, *([1] * (f.ndim - 2)))
    f_pos = f.clamp_min(tiny)
    feq_pos = f_eq.clamp_min(tiny)
    d = feq_pos - f_pos
    s2 = (d * d / feq_pos).sum(dim=1, keepdim=True)
    s3 = -(d**3 / (feq_pos * feq_pos)).sum(dim=1, keepdim=True)
    series = torch.where(
        s2 > tiny,
        ELBM_BGK_ALPHA - s3 / (3.0 * s2.clamp_min(tiny)),
        torch.full_like(s2, ELBM_BGK_ALPHA),
    )
    bgk = torch.full_like(series, ELBM_BGK_ALPHA)
    alpha, projected = reference_projection(f, f_eq, series, alpha_ref=bgk, floor=floor)
    converged = s2 <= s2_series_max * f.sum(dim=1, keepdim=True)
    iterations = torch.zeros(alpha.shape, dtype=torch.int32)
    if bool(converged.all()):
        return alpha, converged, iterations, projected
    d0 = (d * (torch.log(f_pos) - log_w + 1.0)).sum(dim=1, keepdim=True)
    for _ in range(max(1, max_iterations)):
        active = ~converged
        x = (alpha * d / f_pos).clamp_min(-1.0 + eps)
        chord = f_pos * ((1.0 + x) * torch.log1p(x) - x)
        residual = d0 + chord.sum(dim=1, keepdim=True) / alpha
        slope = (d * alpha * torch.log1p(x) - chord).sum(dim=1, keepdim=True) / (
            alpha * alpha
        )
        step = torch.where(
            slope.abs() <= eps, torch.zeros_like(residual), residual / slope
        )
        proposal, moved = reference_projection(
            f, f_eq, alpha - step, alpha_ref=alpha, floor=floor
        )
        alpha = torch.where(active, proposal, alpha)
        projected = projected | (active & moved)
        iterations = iterations + active.to(torch.int32)
        converged = converged | (active & (step.abs() <= tolerance))
        if bool(converged.all()):
            break
    return alpha, converged, iterations, projected
