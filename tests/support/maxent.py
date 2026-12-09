# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The maximum-entropy Newton solve the dense way: the oracle the fused one is held to.

One iteration of the damped Newton solve of ``sum_q basis_q exp(log_w_q + lambda .
basis_q) = target``, per cell: the step solves ``(J + reg I) delta = residual`` with a
dense LU, is clipped, and is the first of ``1, 1/2, ...`` times that lowers the residual's
norm; then the multipliers are clamped and the zeroth is shifted so the channels sum to
exactly the target's. No unrolling, no chunks, no fused trial residuals.
"""

from __future__ import annotations

import torch

Tensor = torch.Tensor


def reference_newton(
    log_w: Tensor,
    basis: Tensor,
    target: Tensor,
    init: Tensor,
    *,
    max_iterations: int,
    atol: float,
    delta_clip: float | None,
    line_search_steps: int,
    jacobian_reg: float,
    lambda_clamp: float | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(lambdas, feq, converged, cell_iters)`` of the solve."""
    moments = basis.shape[1]
    identity = torch.eye(moments, dtype=target.dtype)

    def clamp(x: Tensor) -> Tensor:
        return x if lambda_clamp is None else x.clamp(-lambda_clamp, lambda_clamp)

    def norm_at(lam: Tensor) -> Tensor:
        return (torch.exp(log_w + lam @ basis.T) @ basis - target).abs().amax(dim=1)

    lam = clamp(init.clone())
    converged = torch.zeros(lam.shape[0], dtype=torch.bool)
    cell_iters = torch.zeros(lam.shape[0], dtype=torch.int32)
    for _ in range(max_iterations):
        feq = torch.exp(log_w + lam @ basis.T)
        residual = feq @ basis - target
        norm = residual.abs().amax(dim=1)
        converged = converged | (norm < atol)
        if bool(converged.all()):
            break
        active = ~converged
        cell_iters = torch.where(active, cell_iters + 1, cell_iters)
        jacobian = torch.einsum("nq,qa,qb->nab", feq, basis, basis)
        delta = torch.linalg.solve(
            jacobian + jacobian_reg * identity, residual.unsqueeze(-1)
        ).squeeze(-1)
        if delta_clip is not None:
            largest = delta.abs().amax(dim=1, keepdim=True).clamp_min(delta_clip)
            delta = delta * (delta_clip / largest)
        if line_search_steps > 0:
            chosen = lam.clone()
            accepted = torch.zeros_like(active)
            for k in range(line_search_steps):
                trial = lam - 0.5**k * delta
                better = (norm_at(trial) < norm) & active & ~accepted
                chosen = torch.where(better.unsqueeze(1), trial, chosen)
                accepted = accepted | better
            lam = torch.where(active.unsqueeze(1), chosen, lam)
        else:
            lam = torch.where(active.unsqueeze(1), lam - delta, lam)
        lam = torch.where(active.unsqueeze(1), clamp(lam), lam)

    total = torch.exp(log_w + lam @ basis.T).sum(dim=1)
    shift = torch.log(target[:, 0] / total.clamp_min(torch.finfo(lam.dtype).tiny))
    lam = clamp(torch.cat([lam[:, :1] + shift.unsqueeze(1), lam[:, 1:]], dim=1))
    feq = torch.exp(log_w + lam @ basis.T)
    reached = (feq @ basis - target).abs().amax(dim=1) < atol
    return lam, feq, reached | converged, cell_iters
