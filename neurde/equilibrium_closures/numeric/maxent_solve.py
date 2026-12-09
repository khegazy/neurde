# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the damped Newton solve of the maximum-entropy Levermore equilibria.

The file is separate because ``neurde.utils.newton`` holds only the parts of a Newton
solve that do not depend on the problem. ``maxent.py`` holds the closure classes that
call these functions, and the tests call them directly.

The solve finds the multipliers ``lambda`` of ``f_q = exp(log_w_q + lambda . basis_q)``
that reproduce the target moments. The host loop that runs the solve in chunks and sets
the finished cells aside is :func:`neurde.utils.newton.driver.run_chunks`. The iteration
it runs is :func:`maxent_newton_chunk`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.simulation.metrics import PendingSample
from neurde.simulation.statistics import SolverStepStats, iter_stats_on_device
from neurde.utils.compile import fused
from neurde.utils.newton.driver import (
    CHUNK,
    COMPACT_FRACTION,
    COMPACT_MIN_CELLS,
    Cells,
    run_chunks,
)
from neurde.utils.newton.warm_start import LambdaWarmStart
from neurde.utils.tensor import dtype_eps, dtype_tiny

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice


def build_maxent_basis(lattice: Lattice, numeric: Numeric) -> torch.Tensor:
    """
    Build the basis of the maximum-entropy solve.

    Args:
        lattice: The velocity set.
        numeric: The dtype and device of the basis.

    Returns:
        The basis, shape ``(Q, D + 1)``, with the columns ``[1, c_x, c_y, ...]``.
    """
    return torch.cat(
        [numeric.ones((lattice.Q, 1)), numeric.tensor(lattice.velocities)], dim=1
    )


def flatten_log_weights(
    log_w: torch.Tensor,
    *,
    batch_size: int,
    spatial_shape: tuple[int, ...],
    num_cells: int,
    q: int,
) -> torch.Tensor:
    """
    Broadcast the log weights to ``(B, Q, *spatial)`` and flatten them to ``(N, Q)``.

    Args:
        log_w: The log weights. A leading size of 1 broadcasts over the batch, and
            missing trailing axes broadcast over the grid.
        batch_size: Batch size ``B``.
        spatial_shape: The spatial shape of the grid.
        num_cells: The number of cells ``N``, the product of the batch size and the
            spatial sizes.
        q: The number of channels ``Q``.

    Returns:
        The log weights, shape ``(N, Q)``.
    """
    if log_w.shape[0] == 1 and batch_size != 1:
        log_w = log_w.expand(batch_size, *log_w.shape[1:])
    while log_w.ndim < 2 + len(spatial_shape):
        log_w = log_w.unsqueeze(-1)
    if log_w.shape[2:] != spatial_shape:
        log_w = log_w.expand(-1, -1, *spatial_shape)
    return torch.movedim(log_w, 1, -1).reshape(num_cells, q)


def maxent_isothermal_initial_guess(
    density_flat: torch.Tensor,
    velocity_flat: torch.Tensor,
    log_w: torch.Tensor,
    basis: torch.Tensor,
    *,
    floor: float,
) -> torch.Tensor:
    """
    Return the closed-form maximum-entropy multipliers of the mass and the momentum.

    The multipliers serve as a compressible warm start, where Newton relaxes the energy.
    They are also the exact isothermal initializer when ``log_w`` is the same in every
    cell.

    Args:
        density_flat: The density of each cell, shape ``(N,)``.
        velocity_flat: The mean velocity of each cell, shape ``(N, D)``.
        log_w: The log weights, shape ``(Q,)`` or ``(N, Q)``.
        basis: The basis, shape ``(Q, D + 1)``.
        floor: Lower bound of the density before its logarithm.

    Returns:
        The multipliers, shape ``(N, D + 1)``.
    """
    c = basis[:, 1:]
    if log_w.ndim == 1:
        log_w = log_w.unsqueeze(0).expand(density_flat.shape[0], -1)
    weights = log_w.exp()
    second_moment = torch.einsum("nq,qd->nd", weights, c.square()).clamp_min(
        dtype_eps(weights)
    )
    beta = velocity_flat / second_moment
    log_partition = torch.logsumexp(log_w + beta @ c.T, dim=1)
    alpha = torch.log(density_flat.clamp_min(floor)) - log_partition
    return torch.cat([alpha.unsqueeze(1), beta], dim=1)


def maxent_merge_warm_start_lambdas(
    carry: LambdaWarmStart,
    fallback: torch.Tensor,
    *,
    batch_size: int,
    spatial_shape: tuple[int, ...],
    num_constraints: int,
) -> torch.Tensor:
    """
    Merge the warm-start multipliers of each cell with the fallback multipliers.

    Only the cells that converged at the previous step reuse the stored multipliers. All
    other cells take *fallback*, zeros or the analytic guess. A carry made on another
    grid or batch size is not a guess for this one, so the whole solve takes *fallback*.

    Args:
        carry: The warm start of the region.
        fallback: The fallback multipliers, shape ``(N, P)``.
        batch_size: Batch size ``B`` of the solve.
        spatial_shape: The spatial shape of the grid of the solve.
        num_constraints: The number of constraints ``P``, which is ``D + 1``.

    Returns:
        The initial multipliers, shape ``(N, P)``.
    """
    raw, mask = carry.lambdas, carry.lambdas_converged_mask
    if raw is None or mask is None or not carry.fits(batch_size, spatial_shape):
        return fallback
    num_cells = batch_size * math.prod(spatial_shape)
    stored = torch.movedim(raw, 1, -1).reshape(num_cells, num_constraints)
    mask_flat = mask.reshape(num_cells).to(dtype=torch.bool)
    return torch.where(mask_flat.unsqueeze(1), stored, fallback)


def maxent_store_lambdas_state(
    carry: LambdaWarmStart,
    lambdas: torch.Tensor,
    *,
    batch_size: int,
    spatial_shape: tuple[int, ...],
    num_constraints: int,
    converged_mask: torch.Tensor,
) -> None:
    """
    Store the multipliers and the per-cell convergence mask in a warm start.

    Args:
        carry: The warm start. The function changes it in place.
        lambdas: The multipliers, shape ``(N, P)``.
        batch_size: Batch size ``B``.
        spatial_shape: The spatial shape of the grid.
        num_constraints: The number of constraints ``P``.
        converged_mask: Whether each cell converged, shape ``(N,)``.
    """
    field = lambdas.reshape(batch_size, *spatial_shape, num_constraints)
    carry.lambdas = torch.movedim(field, -1, 1)
    carry.lambdas_converged_mask = converged_mask.reshape(
        batch_size, *spatial_shape
    ).unsqueeze(1)


@dataclass(frozen=True, slots=True)
class NewtonStats:
    """
    The record of a :func:`maxent_newton_solve`.

    The record holds the counts that the host kept and the numbers that the device
    holds. The properties read the device, so each of them is a device sync.
    ``iterations`` counts the iterations of the loop. The ``*_cell_*`` counts sum over
    the cells that an iteration computed. A solve that sets the finished cells aside
    computes fewer.

    Args:
        iterations: Number of iterations of the loop.
        residual_cell_evals: Number of residual evaluations, summed over cells.
        newton_cell_bodies: Number of Newton iteration bodies, summed over cells.
        line_search_cell_evals: Number of line-search residual evaluations, summed over
            cells.
        device: The statistics on the device, shape ``(8,)``. The entries are iter_mean,
            iter_p95, iter_max, converged_frac, residual_max, clamp_frac, fallback_frac
            and hit_max_iter_frac. A Newton solve has no fallback, so fallback_frac is
            0. hit_max_iter_frac is the fraction of the cells that did not converge.
    """

    iterations: int
    residual_cell_evals: int
    newton_cell_bodies: int
    line_search_cell_evals: int
    device: torch.Tensor

    @property
    def iter_max(self) -> float:
        """The largest number of iterations of any cell."""
        return float(self.device[2])

    @property
    def converged_frac(self) -> float:
        """The fraction of the cells that converged."""
        return float(self.device[3])

    @property
    def converged(self) -> bool:
        """Whether every cell converged."""
        return self.converged_frac == 1.0

    @property
    def clamp_frac(self) -> float:
        """The fraction of the multiplier slots that the clamp changed."""
        return float(self.device[5])

    def pending(self, sample_count: int) -> PendingSample:
        """
        Return these statistics as a sample for the run's statistics.

        The sample stays on the device.

        Args:
            sample_count: The number of cells that the statistics cover.

        Returns:
            The pending sample.
        """
        return SolverStepStats.pending(self.device, sample_count=sample_count)


@dataclass(slots=True)
class _Work:
    """What the host keeps count of while a solve runs (see :class:`NewtonStats`)."""

    clamp_stats: torch.Tensor
    iterations: int = 0
    residual_cell_evals: int = 0
    newton_cell_bodies: int = 0
    line_search_cell_evals: int = 0


def maxent_newton_chunk(
    log_w: torch.Tensor,
    basis: torch.Tensor,
    target: torch.Tensor,
    lambdas: torch.Tensor,
    converged: torch.Tensor,
    cell_iters: torch.Tensor,
    atol: float,
    delta_clip: float | None,
    lambda_clamp: float | None,
    jacobian_reg: float,
    pivot_floor: float,
    iterations: int,
    trial_steps: tuple[float, ...],
    retry: bool,
    max_cell_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run damped Newton iterations on the multipliers of every cell, with no device read.

    An iteration of a cell that is still active computes the moment residual
    ``r = sum_q basis_q feq_q - target`` and the Jacobian
    ``J = sum_q feq_q basis_q basis_q^T``. Here
    ``feq_q = exp(log_w_q + lambda . basis_q)``. The step ``delta`` solves
    ``(J + jacobian_reg I) delta = r``. The code clips ``delta`` to *delta_clip* in its
    largest component.

    The update takes the first of *trial_steps* that lowers the norm of the residual. A
    trial step is a fraction of ``delta``: ``1, 1/2, ...``. With no trial step, the
    update takes all of ``delta``. A cell that no trial step helps is ``stalled``. Then
    every multiplier is clamped to *lambda_clamp*.

    A converged cell (norm below *atol*) is frozen. So an iteration after the last cell
    has converged changes nothing. A cell is active for at most *max_cell_iters*
    iterations. The count includes an iteration when the cell moved. With *retry* it
    includes an iteration when the cell was tried. The caller retries the stalled cells
    with the smaller steps, after it tried the full step alone for every cell.

    The residual at a trial step reuses the exponentials of the iteration.
    ``feq_q exp(-s delta . basis_q)`` is ``feq_q`` at ``lambda - s delta``.

    The code is written over unrolled channels and multipliers, one cell per element.
    Compiled with :func:`~neurde.utils.compile.fused`, it is a few kernels. A
    ``torch.linalg.solve`` and a dozen small ops per iteration would be bound by their
    launches. ``J`` is a sum of positive weights times outer products. So ``J + reg I``
    is symmetric positive definite, and its Cholesky factorization is the solve. Each
    pivot is at least ``reg`` in exact arithmetic. *pivot_floor* only keeps roundoff
    from making one non-positive.

    The function sums nothing over cells. A sum inside the compiled function would be a
    reduction of a graph of any number of cells. Inductor cannot split such a reduction
    across blocks (one block, about 1 ms for 150k cells). The reduction would also
    recompute the iterations of every cell inside it. The caller sums the tallies.

    Args:
        log_w: The log weights, shape ``(N, Q)``.
        basis: The basis, shape ``(Q, P)``.
        target: The target moments, shape ``(N, P)``.
        lambdas: The multipliers, shape ``(N, P)``.
        converged: Whether each cell converged, shape ``(N,)``.
        cell_iters: The iterations that each cell has used, shape ``(N,)``.
        atol: Absolute tolerance on the infinity norm of the residual.
        delta_clip: Bound on the largest component of the step. ``None`` sets no bound.
        lambda_clamp: Bound on the absolute value of each multiplier. ``None`` sets no
            bound.
        jacobian_reg: Tikhonov regularization added to the diagonal of the Jacobian.
        pivot_floor: Lower bound of a Cholesky pivot.
        iterations: Number of iterations to run.
        trial_steps: The fractions of the step to try, in order.
        retry: Whether this call retries the stalled cells with the smaller steps.
        max_cell_iters: Number of iterations after which a cell stops.

    Returns:
        The multipliers ``(N, P)``, the convergence mask ``(N,)``, the iteration count
        of each cell ``(N,)`` and the tallies ``(N, 4)``. The tallies hold four numbers
        per cell. The first says whether the cell has neither converged nor used up
        *max_cell_iters*. The second says whether no step of *trial_steps* lowered its
        residual (``stalled``). The third counts the multipliers it clamped. The fourth
        counts the multiplier slots it was active for.
    """
    num_channels, num_moments = basis.shape
    lam = [lambdas[:, a] for a in range(num_moments)]
    goal = [target[:, a] for a in range(num_moments)]
    clamp_hits = torch.zeros_like(lam[0])
    active_iters = torch.zeros_like(lam[0])
    stalled = torch.zeros_like(converged)

    for _ in range(iterations):
        feq: list[torch.Tensor] = []
        residual = [-g for g in goal]
        jacobian = {
            (a, b): torch.zeros_like(lam[0])
            for a in range(num_moments)
            for b in range(a + 1)
        }
        for q in range(num_channels):
            exponent = log_w[:, q]
            for a in range(num_moments):
                exponent = exponent + basis[q, a] * lam[a]
            weight = torch.exp(exponent)
            feq.append(weight)
            for a in range(num_moments):
                residual[a] = residual[a] + basis[q, a] * weight
                for b in range(a + 1):
                    jacobian[a, b] = jacobian[a, b] + basis[q, a] * basis[q, b] * weight
        norm = torch.stack(residual, dim=1).abs().amax(dim=1)
        converged = converged | (norm < atol)
        active = ~converged & (cell_iters < max_cell_iters)

        # (J + reg I) = L L^T, then L y = r and L^T delta = y.
        for a in range(num_moments):
            jacobian[a, a] = jacobian[a, a] + jacobian_reg
        factor: dict[tuple[int, int], torch.Tensor] = {}
        for a in range(num_moments):
            for b in range(a):
                inner = jacobian[a, b]
                for k in range(b):
                    inner = inner - factor[a, k] * factor[b, k]
                factor[a, b] = inner / factor[b, b]
            pivot = jacobian[a, a]
            for k in range(a):
                pivot = pivot - factor[a, k] * factor[a, k]
            factor[a, a] = pivot.clamp_min(pivot_floor).sqrt()
        forward: list[torch.Tensor] = []
        for a in range(num_moments):
            row = residual[a]
            for k in range(a):
                row = row - factor[a, k] * forward[k]
            forward.append(row / factor[a, a])
        delta: list[torch.Tensor] = [torch.empty(0)] * num_moments
        for a in reversed(range(num_moments)):
            row = forward[a]
            for k in range(a + 1, num_moments):
                row = row - factor[k, a] * delta[k]
            delta[a] = row / factor[a, a]

        if delta_clip is not None:
            largest = torch.stack(delta, dim=1).abs().amax(dim=1).clamp_min(delta_clip)
            delta = [d * (delta_clip / largest) for d in delta]

        if trial_steps:
            trial = [[-g for g in goal] for _ in trial_steps]
            for q in range(num_channels):
                slope = basis[q, 0] * delta[0]
                for a in range(1, num_moments):
                    slope = slope + basis[q, a] * delta[a]
                for k, fraction in enumerate(trial_steps):
                    moved = feq[q] * torch.exp(-fraction * slope)
                    for a in range(num_moments):
                        trial[k][a] = trial[k][a] + basis[q, a] * moved
            step = torch.zeros_like(norm)
            found = torch.zeros_like(active)
            for k, fraction in enumerate(trial_steps):
                better = torch.stack(trial[k], dim=1).abs().amax(dim=1) < norm
                step = torch.where(better & ~found, fraction, step)
                found = found | better
            move = active & found
            stalled = stalled | (active & ~found)
            lam = [
                torch.where(move, lam[a] - step * delta[a], lam[a])
                for a in range(num_moments)
            ]
            counted = active if retry else move
        else:
            lam = [
                torch.where(active, lam[a] - delta[a], lam[a])
                for a in range(num_moments)
            ]
            counted = active
        cell_iters = torch.where(counted, cell_iters + 1, cell_iters)
        active_iters = active_iters + counted

        if lambda_clamp is not None:
            for a in range(num_moments):
                clamped = lam[a].clamp(min=-lambda_clamp, max=lambda_clamp)
                clamp_hits = clamp_hits + (~torch.isclose(lam[a], clamped) & active)
                lam[a] = torch.where(active, clamped, lam[a])

    # The last update's convergence, so a solve that has converged says so now and not
    # an iteration later.
    residual = [-g for g in goal]
    for q in range(num_channels):
        exponent = log_w[:, q]
        for a in range(num_moments):
            exponent = exponent + basis[q, a] * lam[a]
        weight = torch.exp(exponent)
        for a in range(num_moments):
            residual[a] = residual[a] + basis[q, a] * weight
    converged = converged | (torch.stack(residual, dim=1).abs().amax(dim=1) < atol)
    tallies = torch.stack(
        [
            (~(converged | (cell_iters >= max_cell_iters))).to(lam[0].dtype),
            stalled.to(lam[0].dtype),
            clamp_hits,
            active_iters * num_moments,
        ],
        dim=1,
    )
    return torch.stack(lam, dim=1), converged, cell_iters, tallies


def maxent_start(
    lambdas: torch.Tensor, lambda_clamp: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Clamp the initial multipliers and count the clamps of each cell.

    Args:
        lambdas: The initial multipliers, shape ``(N, P)``.
        lambda_clamp: Bound on the absolute value of each multiplier. ``None`` sets no
            bound.

    Returns:
        The clamped multipliers, shape ``(N, P)``, and the number of multipliers that
        the clamp changed in each cell, shape ``(N,)``.
    """
    if lambda_clamp is None:
        return lambdas, torch.zeros_like(lambdas[:, 0])
    clamped = lambdas.clamp(min=-lambda_clamp, max=lambda_clamp)
    return clamped, (~torch.isclose(lambdas, clamped)).sum(dim=1).to(lambdas.dtype)


def maxent_finish(
    log_w: torch.Tensor,
    basis: torch.Tensor,
    target: torch.Tensor,
    lambdas: torch.Tensor,
    converged: torch.Tensor,
    cell_iters: torch.Tensor,
    atol: float,
    lambda_clamp: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the solution of a solve.

    The zeroth moment is what a collision that relaxes toward ``feq`` conserves: mass
    for ``F`` and energy for ``G``. The tolerance ``atol`` leaves up to that much of it
    in the moment of ``feq``. The relaxation then creates it at every step. A tolerance
    of 1e-6 made the compressible energy drift by 2e-7 per step, and a tolerance of
    1e-12 by 1e-13. The multiplier of the zeroth moment solves exactly, in closed form,
    because ``basis[:, 0]`` is 1. The function shifts it.

    Args:
        log_w: The log weights, shape ``(N, Q)``.
        basis: The basis, shape ``(Q, P)``.
        target: The target moments, shape ``(N, P)``.
        lambdas: The multipliers, shape ``(N, P)``.
        converged: Whether each cell converged, shape ``(N,)``.
        cell_iters: The iterations that each cell used, shape ``(N,)``.
        atol: Absolute tolerance on the infinity norm of the residual.
        lambda_clamp: Bound on the absolute value of each multiplier. ``None`` sets no
            bound.

    Returns:
        The multipliers ``(N, P)``, the equilibrium ``feq`` ``(N, Q)``, the convergence
        mask ``(N,)``, the steps used ``(N,)`` and the residual norm ``(N,)``.
    """
    num_channels, num_moments = basis.shape
    lam = [lambdas[:, a] for a in range(num_moments)]
    total = torch.zeros_like(lam[0])
    for q in range(num_channels):
        exponent = log_w[:, q]
        for a in range(num_moments):
            exponent = exponent + basis[q, a] * lam[a]
        total = total + torch.exp(exponent)
    tiny = dtype_tiny(lambdas)
    lam[0] = lam[0] + torch.log(target[:, 0] / total.clamp_min(tiny))
    if lambda_clamp is not None:
        lam = [x.clamp(min=-lambda_clamp, max=lambda_clamp) for x in lam]
    feq: list[torch.Tensor] = []
    residual = [-target[:, a] for a in range(num_moments)]
    for q in range(num_channels):
        exponent = log_w[:, q]
        for a in range(num_moments):
            exponent = exponent + basis[q, a] * lam[a]
        weight = torch.exp(exponent)
        feq.append(weight)
        for a in range(num_moments):
            residual[a] = residual[a] + basis[q, a] * weight
    residual_norm = torch.stack(residual, dim=1).abs().amax(dim=1)
    reached = residual_norm < atol
    # Cells that cleared atol on the first residual check never took a Newton
    # step (cell_iters=0); report 1 so means match "at least one residual eval".
    steps_used = torch.where(
        (cell_iters == 0) & reached, torch.ones_like(cell_iters), cell_iters
    )
    # Prefer the live loop mask when it agrees; final residual wins if drift.
    return (
        torch.stack(lam, dim=1),
        torch.stack(feq, dim=1),
        reached | converged,
        steps_used,
        residual_norm,
    )


def maxent_solve_stats(
    steps_used: torch.Tensor,
    converged: torch.Tensor,
    residual_norm: torch.Tensor,
    clamp_stats: torch.Tensor,
    max_steps: int,
) -> torch.Tensor:
    """
    Return the statistics of a solve as one tensor.

    Args:
        steps_used: The steps that each cell used, shape ``(N,)``.
        converged: Whether each cell converged, shape ``(N,)``.
        residual_norm: The residual norm of each cell, shape ``(N,)``.
        clamp_stats: The clamp count and the number of multiplier slots, shape ``(2,)``.
        max_steps: The step limit of a cell.

    Returns:
        The statistics in float64, shape ``(8,)``, in the order of
        :attr:`NewtonStats.device`.
    """
    dtype = residual_norm.dtype
    converged_frac = converged.to(dtype).mean()
    return torch.stack(
        [
            *iter_stats_on_device(steps_used, max_steps=max_steps).to(dtype).unbind(),
            converged_frac,
            residual_norm.max(),
            clamp_stats[0] / clamp_stats[1].clamp_min(1.0),
            torch.zeros_like(clamp_stats[0]),
            1.0 - converged_frac,
        ]
    ).to(torch.float64)


@torch.compiler.disable
def maxent_newton_solve(
    log_w: torch.Tensor,
    basis: torch.Tensor,
    target: torch.Tensor,
    lambdas_init: torch.Tensor,
    *,
    max_iterations: int,
    atol: float,
    delta_clip: float | None,
    line_search_steps: int,
    jacobian_reg: float | None = None,
    lambda_clamp: float | None = 1e6,
    compact_fraction: float = COMPACT_FRACTION,
    compact_min_cells: int = COMPACT_MIN_CELLS,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    NewtonStats,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Solve the moment constraints with damped Newton on the Lagrange multipliers.

    Convergence is per cell. A cell whose residual infinity norm is below *atol* is
    frozen and stops contributing Newton updates. The outer loop exits when every cell
    has converged or *max_iterations* is reached.

    Suppose fewer than *compact_fraction* of the cells being iterated are unfinished,
    and there are at least *compact_min_cells* of them. The loop then sets the finished
    cells aside and goes on with the others alone. A cell's iterations depend on no
    other cell's, so the answer is the same. The device read of the chunk says when to
    compact, and the gather costs one more.

    The function reads the device only for the check that ends the loop and the check
    that ends a line search. Both decide what runs next. The clamp and residual
    statistics accumulate on the device and are read when the statistics of the run are.

    Args:
        log_w: The log weights, shape ``(N, Q)`` or ``(Q,)``.
        basis: The basis, shape ``(Q, P)``, with ``P = D + 1``.
        target: The target moments, shape ``(N, P)``.
        lambdas_init: The initial multipliers, shape ``(N, P)``.
        max_iterations: Maximum number of iterations of a cell.
        atol: Absolute tolerance on the infinity norm of the residual.
        delta_clip: Bound on the largest component of the step. ``None`` sets no bound.
        line_search_steps: Number of trial step sizes ``1, 1/2, 1/4, ...``. 0 turns the
            line search off.
        jacobian_reg: Tikhonov regularization of the Jacobian (``J + reg * I``).
            ``None`` selects :func:`~neurde.utils.tensor.dtype_eps` of *target*.
        lambda_clamp: Bound on the absolute value of each multiplier, applied after
            every accepted update. ``None`` turns the clamp off.
        compact_fraction: The fraction of unfinished cells below which the loop sets the
            finished cells aside.
        compact_min_cells: The least number of unfinished cells for which the loop sets
            the others aside.

    Returns:
        The multipliers ``(N, P)``, the equilibrium ``feq_flat`` ``(N, Q)``, the
        :class:`NewtonStats`, the convergence mask ``(N,)`` and the steps each cell used
        ``(N,)``. The steps have a floor of 1 for a cell that converged on the initial
        residual check. The statistics report the mean, the 95th percentile and the
        maximum of the steps. They also report the cell-weighted counters of the work
        done, which are the FLOPs.
    """
    if log_w.ndim == 1:
        log_w = log_w.unsqueeze(0).expand(lambdas_init.shape[0], -1)
    if jacobian_reg is None:
        jacobian_reg = dtype_eps(target)

    n_cells = lambdas_init.shape[0]
    device = lambdas_init.device
    compute_dtype = log_w.dtype
    basis = basis.to(device=device, dtype=compute_dtype)
    target = target.to(device=device, dtype=compute_dtype)
    converged = torch.zeros(n_cells, dtype=torch.bool, device=device)
    # Loop counter: int32 in-kernel; published cell maps cast to uint8 (see cell_maps).
    cell_iters = torch.zeros(n_cells, dtype=torch.int32, device=device)

    lambdas, start_hits = fused(maxent_start)(
        lambdas_init.to(device=device, dtype=compute_dtype), lambda_clamp
    )
    start_total = start_hits.sum()
    work = _Work(
        clamp_stats=torch.stack(
            [start_total, torch.full_like(start_total, float(lambdas.numel()))]
        )
    )
    chunk_of = fused(maxent_newton_chunk)
    pivot_floor = max(jacobian_reg, dtype_tiny(target))

    # The full step first: nearly every iteration takes it. A cell it does not help is
    # tried again with the smaller steps, once its chunk is over.
    first_steps = (1.0,) if line_search_steps > 0 else ()
    smaller_steps = tuple(0.5**k for k in range(1, line_search_steps))

    def chunk(state: Cells, inputs: Cells, single: bool) -> tuple[Cells, torch.Tensor]:
        lambdas, converged, cell_iters = state
        log_w, target = inputs
        lambdas, converged, cell_iters, tallies = chunk_of(
            log_w,
            basis,
            target,
            lambdas,
            converged,
            cell_iters,
            atol,
            delta_clip,
            lambda_clamp,
            jacobian_reg,
            pivot_floor,
            1 if single else min(CHUNK, max_iterations),
            first_steps,
            False,
            max_iterations,
        )
        return (lambdas, converged, cell_iters), tallies

    def settle(
        state: Cells, inputs: Cells, tallies: torch.Tensor, single: bool, n_active: int
    ) -> tuple[Cells, int, bool]:
        lambdas, converged, cell_iters = state
        log_w, target = inputs
        iterations = 1 if single else min(CHUNK, max_iterations)
        work.iterations += iterations
        work.newton_cell_bodies += iterations * n_active
        work.line_search_cell_evals += iterations * len(first_steps) * n_active
        work.residual_cell_evals += (iterations * (1 + len(first_steps)) + 1) * n_active
        sums = tallies.sum(dim=0)
        work.clamp_stats = work.clamp_stats + sums[2:]
        unfinished, retrying = sums[:2].tolist()
        finished = not unfinished
        if retrying and not smaller_steps:
            # One trial step and it did not help: the iteration is spent, nothing moves.
            stalled = tallies[:, 1] > 0
            cell_iters = torch.where(stalled, cell_iters + 1, cell_iters)
            finished = bool((converged | (cell_iters >= max_iterations)).all())
        elif retrying:
            stalled = tallies[:, 1] > 0
            moved, retried, cell_iters, retry_tallies = chunk_of(
                log_w,
                basis,
                target,
                lambdas,
                converged | ~stalled,
                cell_iters,
                atol,
                delta_clip,
                lambda_clamp,
                jacobian_reg,
                pivot_floor,
                1,
                smaller_steps,
                True,
                max_iterations,
            )
            lambdas = moved
            converged = torch.where(stalled, retried, converged)
            work.clamp_stats = work.clamp_stats + retry_tallies.sum(dim=0)[2:]
            work.iterations += 1
            work.newton_cell_bodies += n_active
            work.line_search_cell_evals += len(smaller_steps) * n_active
            work.residual_cell_evals += (1 + len(smaller_steps) + 1) * n_active
            finished = bool((converged | (cell_iters >= max_iterations)).all())
        return (lambdas, converged, cell_iters), unfinished, finished

    lambdas, converged, cell_iters = run_chunks(
        chunk,
        settle,
        (lambdas, converged, cell_iters),
        (log_w, target),
        n_cells=n_cells,
        passes=max_iterations,
        active_of=lambda state: ~(state[1] | (state[2] >= max_iterations)),
        compact_min_cells=compact_min_cells,
        compact_fraction=compact_fraction,
    )

    lambdas, feq_flat, converged_mask, steps_used, residual_norm = fused(maxent_finish)(
        log_w, basis, target, lambdas, converged, cell_iters, atol, lambda_clamp
    )
    work.residual_cell_evals += n_cells
    if n_cells:
        on_device = maxent_solve_stats(
            steps_used, converged_mask, residual_norm, work.clamp_stats, max_iterations
        )
    else:  # nothing to solve is solved
        on_device = torch.tensor(
            [0, 0, 0, 1, 0, 0, 0, 0], dtype=torch.float64, device=device
        )
    stats = NewtonStats(
        iterations=work.iterations,
        residual_cell_evals=work.residual_cell_evals,
        newton_cell_bodies=work.newton_cell_bodies,
        line_search_cell_evals=work.line_search_cell_evals,
        device=on_device,
    )
    return lambdas, feq_flat, stats, converged_mask, steps_used
