# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold a fixed-point solver for deep-equilibrium models, with the implicit gradient.

The solver finds ``y = g(y)`` and differentiates the solution without unrolling the
iteration. It uses the implicit function theorem ([@Bai2019]). With
``y⋆ = g(y⋆; θ)``, the gradient is

    dL/dθ = (∂g/∂θ)ᵀ (I − Jᵀ)⁻¹ dL/dy⋆,        J = ∂g/∂y at y⋆.

The file knows nothing of entropy or stabilizer, so ``native_deq.py``, its only importer,
hands it any map ``g``. A merge into the model would tie the solver to one model.

The forward solve runs without a graph, in the precision of the state. The solver then
evaluates the map ``g`` once more with a graph at the solution. A hook on its output
solves the adjoint system ``w = dL/dy⋆ + Jᵀ w``. It uses one vector–Jacobian product
per iteration.

Two things differ from a general-purpose DEQ library:

* Convergence is the *relative* per-cell RMS residual of each sample,
  ``rms(g(y) − y) ≤ tol · rms(y)``. So the tolerance does not depend on the grid size.
* The iteration never waits for the device. A mask freezes the converged samples, and the
  per-sample step counts stay on the device. The host looks at them every
  ``check_every`` iterations only.

References:
  - [@Bai2019]: the implicit gradient of the fixed point.
  - [@Fung2022]: Jacobian-free backpropagation for implicit networks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor

from neurde.config.collisions.entropic.learned.native_deq import DEQSolverConfig
from neurde.utils.tensor import dtype_tiny


class BroydenResult(NamedTuple):
    """
    The best iterate of each sample and what it cost.

    Args:
        solution: The best iterate of each sample, same shape as the start.
        steps: The iterations that each sample was still being updated for, shape
            ``(B,)``.
        residual: The relative RMS residual of the best iterate of each sample, shape
            ``(B,)``.
    """

    solution: Tensor
    steps: Tensor
    residual: Tensor


def relative_residual(residual: Tensor, iterate: Tensor) -> Tensor:
    """
    Compute the per-sample ratio ``rms(residual) / rms(state)``.

    Args:
        residual: The residual of each sample, shape ``(B, d)``.
        iterate: The state of each sample, shape ``(B, d)``.

    Returns:
        The relative residual of each sample, shape ``(B,)``.
    """
    return residual.square().mean(1).sqrt() / iterate.square().mean(1).sqrt().clamp_min(
        dtype_tiny(iterate)
    )


def broyden(
    fn: Callable[[Tensor], Tensor],
    x0: Tensor,
    *,
    max_iterations: int,
    tol: float,
    check_every: int,
    restrict: Callable[[Tensor], Callable[[Tensor], Tensor]] | None = None,
) -> BroydenResult:
    """
    Solve ``x = fn(x)`` per sample with limited-memory "good" Broyden.

    The method keeps the inverse Jacobian of ``g(x) = fn(x) − x`` as
    ``H = −I + Σ uᵢ vᵢᵀ``. It adds one rank-one term per iteration, at most ``max_iterations``
    terms. The update is

        v = Δxᵀ H,    u = (Δx − H Δg) / (v · Δg),

    and the step is ``−H g``. A sample is converged below ``tol``, so ``tol = 0`` runs all
    ``max_iterations`` iterations.

    Samples converge at different rates, and the map is the cost. When *restrict* is
    given, each look at convergence drops the converged samples from the working set.
    The iteration then continues on the other samples alone.

    Args:
        fn: The map ``x -> fn(x)``. It takes and returns a tensor of the shape of *x0*.
        x0: The start, shape ``(B, ...)``. The first axis is the sample axis.
        max_iterations: The largest number of iterations.
        tol: The relative RMS residual below which a sample is converged. It is not
            negative.
        check_every: The number of iterations between the looks of the host at which
            samples have converged.
        restrict: A function that takes the indices of samples in the batch and returns
            ``fn`` for those samples. ``None`` keeps every sample in the working set.

    Returns:
        The best iterate of each sample, its step count and its relative residual.
    """
    shape = x0.shape
    batch = shape[0]
    apply = fn

    def residual_of(x: Tensor) -> Tensor:
        return apply(x.view(-1, *shape[1:])).flatten(1) - x

    x = x0.detach().flatten(1).clone()
    gx = residual_of(x)
    best_x = x.clone()
    best_r = relative_residual(gx, x)
    done = best_r < tol
    steps = torch.zeros(batch, dtype=torch.long, device=x.device)
    Us = x.new_zeros(batch, max_iterations, x.shape[1])
    VTs = x.new_zeros(batch, max_iterations, x.shape[1])
    step = gx  # −H g with H = −I

    found = BroydenResult(x.clone(), steps.clone(), best_r.clone())
    rows: Tensor | None = None  # the batch indices of the working set; None = all

    def settle(which: Tensor) -> None:
        """Write the working samples ``which`` into the result."""
        dest = which if rows is None else rows[which]
        found.solution[dest] = best_x[which]
        found.steps[dest] = steps[which]
        found.residual[dest] = best_r[which]

    for k in range(max_iterations):
        active = ~done
        x_new = x + step * active[:, None]
        gx_new = residual_of(x_new)
        r = relative_residual(gx_new, x_new)
        better = r < best_r
        best_x = torch.where(better[:, None], x_new, best_x)
        best_r = torch.where(better, r, best_r)
        steps += active
        done = done | (best_r < tol)

        if k + 1 < max_iterations:
            dx, dg = x_new - x, gx_new - gx
            U, V = Us[:, :k], VTs[:, :k]
            vT = -dx + torch.einsum("bkd,bk->bd", V, torch.einsum("bkd,bd->bk", U, dx))
            Hdg = -dg + torch.einsum("bkd,bk->bd", U, torch.einsum("bkd,bd->bk", V, dg))
            denominator = (vT * dg).sum(1)
            usable = active & (denominator.abs() > dtype_tiny(x))
            u = (dx - Hdg) / torch.where(usable, denominator, 1.0)[:, None]
            Us[:, k] = torch.where(usable[:, None], u, 0.0)
            VTs[:, k] = torch.where(usable[:, None], vT, 0.0)
            U, V = Us[:, : k + 1], VTs[:, : k + 1]
            step = gx_new - torch.einsum(
                "bkd,bk->bd", U, torch.einsum("bkd,bd->bk", V, gx_new)
            )
        x, gx = x_new, gx_new

        if (k + 1) % check_every == 0:
            unfinished = (~done).nonzero().squeeze(1)
            if unfinished.numel() == 0:
                break
            if restrict is not None and unfinished.numel() < x.shape[0]:
                settle(done.nonzero().squeeze(1))
                rows = unfinished if rows is None else rows[unfinished]
                apply = restrict(rows)
                x, gx, step, best_x, best_r, steps, done, Us, VTs = (
                    t[unfinished]
                    for t in (x, gx, step, best_x, best_r, steps, done, Us, VTs)
                )
    settle(torch.arange(x.shape[0], device=x.device))
    return BroydenResult(found.solution.view(shape), found.steps, found.residual)


def solve(
    g: Callable[[Tensor], Tensor],
    y0: Tensor,
    cfg: DEQSolverConfig,
    *,
    restrict: Callable[[Tensor], Callable[[Tensor], Tensor]] | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Solve the fixed point ``y⋆ = g(y⋆)`` of ``g``, starting from ``y0``.

    The returned tensor is ``g(y⋆)``, which equals ``y⋆`` up to the tolerance. It carries
    the implicit gradient of the parameters of ``g`` and of its closed-over inputs. The
    iteration runs on the damped map ``(1 − λ) y + λ g(y)``. That map has the same fixed
    point and converges where the plain iteration oscillates. The damping does not enter
    the gradient. When there is no graph to build, as in evaluation, the function returns
    ``y⋆``.

    Args:
        g: The map whose fixed point the function finds.
        y0: The start, shape ``(B, ...)``. The first axis is the sample axis.
        cfg: The configuration of the solve and of its implicit gradient.
        restrict: A function that takes the indices of samples and returns ``g`` for
            those samples. It lets the forward solve stop evaluating the samples that
            have converged (see :func:`broyden`).

    Returns:
        A tuple of the solution and the report of the solve. The report holds ``nstep`` and
        ``residual`` per sample. It also holds ``adjoint_nstep``, which the backward pass
        adds when it runs.
    """
    lam = cfg.damping

    def damped(
        fn: Callable[[Tensor], Tensor],
    ) -> Callable[[Tensor], Tensor]:
        return lambda y: (1.0 - lam) * y + lam * fn(y)

    with torch.no_grad():
        found = broyden(
            damped(g),
            y0,
            max_iterations=cfg.max_iterations,
            tol=cfg.tol,
            check_every=cfg.check_every,
            restrict=None if restrict is None else lambda rows: damped(restrict(rows)),
        )
    info = {"nstep": found.steps, "residual": found.residual}
    if not torch.is_grad_enabled():
        return found.solution, info

    z = found.solution.detach().requires_grad_(True)
    gz = g(z)

    def adjoint(grad: Tensor) -> Tensor:
        def vjp(w: Tensor) -> Tensor:
            return torch.autograd.grad(gz, z, w, retain_graph=True)[0]

        match cfg.adjoint:
            case "jacobian_free":
                w, steps = grad, torch.zeros_like(found.steps)
            case "neumann":
                w, term = grad, grad
                for _ in range(cfg.neumann_terms - 1):
                    term = vjp(term)
                    w = w + term
                steps = torch.full_like(found.steps, cfg.neumann_terms - 1)
            case "broyden":
                solved = broyden(
                    lambda w: grad + vjp(w),
                    grad,
                    max_iterations=cfg.adjoint_max_iterations,
                    tol=cfg.adjoint_tol,
                    check_every=cfg.check_every,
                )
                w, steps = solved.solution, solved.steps
        info["adjoint_nstep"] = steps
        return w

    # The hook sits on a copy: a vector-Jacobian product taken from ``gz`` itself would
    # run the hook again.
    out = gz.clone()
    out.register_hook(adjoint)
    return out, info
