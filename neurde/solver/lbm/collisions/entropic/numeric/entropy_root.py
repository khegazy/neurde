# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the ELBM entropy root and the positivity window that bounds it.

The root is the path length ``alpha`` along ``f -> feq`` at which the entropy returns to
its value at ``f``. The file finds it cell by cell.

The Newton realization (``newton.py``) and the learned entropy-root models
(``learned/``) import the file. The Newton realization takes the root by a series where the
departure is small and by a Newton iteration elsewhere (:func:`entropy_alpha`). The
learned models train against the same balance (:func:`calculate_entropy_alpha` and
:func:`project_alpha_positive_populations`). So the file sits under neither family. The H
functional is in :mod:`neurde.kinetic.entropy`. The host loop of the Newton iteration is
:func:`neurde.utils.newton.driver.run_chunks`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.constants import ELBM_BGK_ALPHA, ELBM_OVERRELAX_ALPHA
from neurde.kinetic.entropy import broadcast_weights, population_channels
from neurde.utils.compile import fused
from neurde.utils.newton.direction import scalar_newton_direction
from neurde.utils.newton.driver import (
    CHUNK,
    COMPACT_FRACTION,
    COMPACT_MIN_CELLS,
    Cells,
    run_chunks,
)
from neurde.utils.tensor import dtype_eps, dtype_tiny

if TYPE_CHECKING:
    pass


def elbm_alpha_min(machine_eps: float) -> float:
    """
    Return the lower edge of the classical ELBM isoentropy root, which is ``α > 1``.

    The root is over-relaxed ([@Ansumali2002]). Under-relaxation, ``α ≤ 1``, is a
    different collision and not this search interval.

    Args:
        machine_eps: The epsilon of the working dtype.

    Returns:
        The edge, equal to ``ELBM_OVERRELAX_ALPHA + machine_eps``.
    """
    return ELBM_OVERRELAX_ALPHA + machine_eps


def _finite_or_bgk_alpha(alpha: torch.Tensor) -> torch.Tensor:
    """Replace non-finite ``α`` with the BGK mirror value ``ELBM_BGK_ALPHA``."""
    return torch.where(
        torch.isfinite(alpha),
        alpha,
        alpha.new_full((), ELBM_BGK_ALPHA).expand_as(alpha),
    )


def mirrored_population(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the ELBM mirror point ``f + α (f_eq - f)`` along the entropic segment.

    Args:
        f: The populations.
        f_eq: The equilibrium of the populations, same shape as *f*.
        alpha: The path length. It broadcasts against *f*.

    Returns:
        The mirror point, same shape as *f*.
    """
    return f + alpha * (f_eq - f)


def entropy_population_domain_invalid(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    alpha: torch.Tensor,
    *,
    floor: float,
) -> torch.Tensor:
    """
    Flag where the mirror ``f + α(f_eq − f)`` has a nonpositive population.

    Boltzmann ``H`` needs strictly positive populations ([@Ansumali2002]).
    :func:`calculate_entropy_alpha` clamps the populations to ``dtype_tiny`` before the
    ``log``. This mask is the unclamped check. So the Newton step and the projection can
    refuse that ``α``, and do not treat the clamped ``H`` as a valid residual.

    A population counts as negative only if it is below ``-max(floor, dtype_eps(f))``. So
    roundoff zeros are not flagged.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        alpha: The path length, shape ``(B, 1, *spatial)``.
        floor: The positivity floor that the solver owns.

    Returns:
        A boolean mask, shape ``(B, 1, *spatial)``. It is also true where *alpha* or the
        mirror is not finite.
    """
    alpha_safe = _finite_or_bgk_alpha(alpha)
    f_x = mirrored_population(f, f_eq, alpha_safe)
    slack = max(floor, dtype_eps(f))
    neg = (f_x < -slack).any(dim=1, keepdim=True)
    return neg | ~torch.isfinite(alpha) | ~torch.isfinite(f_x).all(dim=1, keepdim=True)


@dataclass(frozen=True, slots=True)
class AlphaWindow:
    """
    The path lengths ``alpha`` for which the mirror has nonnegative populations.

    The mirror is ``f + alpha (f_eq - f)``, and the window is per cell. Every population
    is linear in ``alpha``, so the admissible ``alpha`` of a cell is an interval. With
    ``d = f_eq - f``, the condition ``f + alpha d >= -slack`` has two forms. Where the
    population falls (``d < 0``), it gives ``alpha <= (f + slack) / -d``. Where the
    population rises, it gives ``alpha >= -(f + slack) / d``. One pass over the
    populations gives the interval. A test of ``alpha`` is then two comparisons of a
    per-cell number, and not a pass over the populations.

    Args:
        lo: The lower end of the interval of each cell, shape ``(B, 1, *spatial)``.
        hi: The upper end of the interval of each cell, same shape.
        blocked: The cells with no admissible ``alpha``. A population in such a cell is
            negative and does not move, or is not finite.
    """

    lo: torch.Tensor
    hi: torch.Tensor
    blocked: torch.Tensor

    def admits(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        Test whether *alpha* lies in the window of each cell.

        Args:
            alpha: The path length, shape ``(B, 1, *spatial)``.

        Returns:
            A boolean mask of the same shape. It is false in a blocked cell.
        """
        return ~self.blocked & (alpha >= self.lo) & (alpha <= self.hi)


def positive_alpha_window(
    f: torch.Tensor, f_eq: torch.Tensor, *, floor: float
) -> AlphaWindow:
    """
    Compute the :class:`AlphaWindow` of every cell of ``f``.

    The mirror toward ``f_eq`` must not go below ``-max(floor, dtype_eps(f))``. So roundoff
    zeros are not flagged. The window holds the boolean outcomes of the populations, and
    the function does not differentiate through it.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        floor: The positivity floor that the solver owns.

    Returns:
        The window of every cell.
    """
    f = f.detach()
    f_eq = f_eq.detach()
    slack = max(floor, dtype_eps(f))
    d = f_eq - f
    head = f + slack
    inf = torch.full((), float("inf"), dtype=f.dtype, device=f.device)
    hi = torch.where(d < 0, head / -d, inf).amin(dim=1, keepdim=True)
    lo = torch.where(d > 0, -head / d, -inf).amax(dim=1, keepdim=True)
    stuck = ((d == 0) & (f < -slack)).any(dim=1, keepdim=True)
    finite = (torch.isfinite(f) & torch.isfinite(f_eq)).all(dim=1, keepdim=True)
    return AlphaWindow(lo, hi, stuck | ~finite)


def project_alpha_positive_populations(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    alpha_prop: torch.Tensor,
    *,
    alpha_ref: torch.Tensor,
    floor: float,
    n_backtrack: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Keep ``f + α(f_eq − f)`` in the nonnegative population domain.

    When the trial mirror has a negative population, the function replaces ``α`` by
    ``(α + alpha_ref) / 2``. It does this for up to ``n_backtrack`` steps. If the mirror
    is still invalid, it uses ``alpha_ref`` itself. The caller must pass a reference that
    is already in the domain. A previous accepted iterate, or BGK ``α = 2``, is one.

    Before that loop, BGK replaces each trial with ``α ≤ 1 + ε``. That is not a step toward
    ``alpha_ref``.

    The function reads whether a trial is in the domain from the :class:`AlphaWindow` of
    the cell, which it finds once. So the backtracking is ``n_backtrack`` halvings of a
    per-cell number, and not as many passes over the populations. The halvings are the
    same ones that a test of every trial against the populations gives. So the result is
    the same. Its derivative with respect to ``alpha_prop`` is ``2^-k`` after ``k``
    halvings.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        alpha_prop: The trial scale. It can be a Newton proposal, a DEQ state or a warm
            start.
        alpha_ref: The backtrack target, in the domain.
        floor: The positivity floor that the solver owns.
        n_backtrack: The largest number of halvings. The function uses at least one.

    Returns:
        A tuple of the projected scale and the projected mask. The mask is true where the
        returned ``α`` differs from the candidate after the undershoot step. That includes
        the hard fallback to *alpha_ref*.
    """
    alpha_min = alpha_prop.new_full((), elbm_alpha_min(dtype_eps(f)))
    bgk = alpha_prop.new_full((), ELBM_BGK_ALPHA)
    candidate = torch.where(alpha_prop <= alpha_min, bgk, alpha_prop)
    candidate = _finite_or_bgk_alpha(candidate)
    ref = _finite_or_bgk_alpha(alpha_ref)
    window = positive_alpha_window(f, f_eq, floor=floor)

    alpha = candidate
    for _ in range(max(1, n_backtrack)):
        alpha = torch.where(window.admits(alpha), alpha, 0.5 * (alpha + ref))

    still_bad = ~window.admits(alpha)
    alpha = torch.where(still_bad, ref, alpha)
    projected = still_bad | ~torch.isclose(alpha, candidate)
    return alpha, projected


def _broadcast_log_weights(
    lattice_weights: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """Return ``log(w)`` shaped to broadcast over ``(B, Q, *spatial)``."""
    return torch.log(broadcast_weights(lattice_weights, like))


def calculate_entropy_alpha(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    lattice_weights: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the entropy ``H(f + α(f_eq - f))`` and ``∂H/∂α``.

    The positivity clamp before the ``log`` uses :func:`~neurde.utils.tensor.dtype_tiny` of
    ``f``. A value that is not finite becomes 0.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        lattice_weights: The lattice weights at the temperature of the cells.
        alpha: The path length, shape ``(B, 1, *spatial)``.

    Returns:
        A tuple of ``H`` and ``∂H/∂α``, each of shape ``(B, 1, *spatial)``.
    """
    alpha_safe = _finite_or_bgk_alpha(alpha)
    weights = broadcast_weights(lattice_weights, f)
    H_alpha = torch.zeros_like(f[:, :1])
    H_der_alpha = torch.zeros_like(f[:, :1])
    for f_c, feq_c, w_c in population_channels(f, f_eq, weights):
        d_c = feq_c - f_c
        f_new = torch.clamp(f_c + alpha_safe * d_c, min=dtype_tiny(f))
        log_ratio = torch.log(f_new) - torch.log(w_c)
        H_alpha = H_alpha + torch.sum(f_new * log_ratio, dim=1, keepdim=True)
        H_der_alpha = H_der_alpha + torch.sum(
            d_c * (log_ratio + 1), dim=1, keepdim=True
        )
    H_alpha = torch.where(torch.isfinite(H_alpha), H_alpha, torch.zeros_like(H_alpha))
    H_der_alpha = torch.where(
        torch.isfinite(H_der_alpha), H_der_alpha, torch.zeros_like(H_der_alpha)
    )
    return H_alpha, H_der_alpha


def _entropy_residual_abs(
    H_f: torch.Tensor,
    H_alpha: torch.Tensor,
    domain_invalid: torch.Tensor,
) -> torch.Tensor:
    """Return ``|H(f) − H(α)|``, zero below dtype eps, ``inf`` for an invalid mirror."""
    G = H_f - H_alpha
    residual = torch.abs(G)
    residual = torch.where(
        residual < dtype_eps(H_f), torch.zeros_like(residual), residual
    )
    return torch.where(
        domain_invalid,
        torch.full_like(residual, torch.inf),
        residual,
    )


def entropy_newton_step(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    lattice_weights: torch.Tensor,
    alpha: torch.Tensor,
    H_f: torch.Tensor,
    *,
    return_stats: bool = False,
    derivative_floor: float,
    floor: float,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Take one Newton step for the scalar entropy-balance root ``G(α)=0``.

    The function evaluates ``H`` and ``H'`` at the input ``α`` to form ``Δ``. It refuses
    the update and leaves ``α`` unchanged in two cases. One is a flat ``|H'|`` with
    ``|G(α)|`` above roundoff (``dtype_eps``). The other is a nonpositive mirror at ``α``.

    The function then projects the returned ``α`` onto the positive populations, toward the
    input, which is the backtrack target. ``residual_abs`` is ``|G|`` at the returned
    ``α`` and not at the input. A caller that marks convergence from ``residual_abs`` must
    store the returned ``α``. It must not freeze at the input.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        lattice_weights: The lattice weights at the temperature of the cells.
        alpha: The current path length, shape ``(B, 1, *spatial)``.
        H_f: The entropy ``H(f)``, shape ``(B, 1, *spatial)``.
        return_stats: Whether to return the statistics of the step too.
        derivative_floor: The size of ``|H'|`` below which the derivative counts as flat.
        floor: The positivity floor that the solver owns.

    Returns:
        The next ``α``. With *return_stats*, a tuple of the next ``α`` and a dict of
        masks and the residual. The keys are ``used_fallback_mask``,
        ``refused_step_mask``, ``domain_invalid_mask``, ``projected_mask`` and
        ``residual_abs``.
    """
    domain_invalid = entropy_population_domain_invalid(f, f_eq, alpha, floor=floor)
    H_new, dH_new = calculate_entropy_alpha(f, f_eq, lattice_weights, alpha)
    G = H_f - H_new
    G = torch.where(torch.abs(G) < dtype_eps(f), torch.zeros_like(G), G)
    Gp = -dH_new
    delta, flat_derivative = scalar_newton_direction(
        G,
        Gp,
        derivative_floor=derivative_floor,
    )
    residual_at_alpha = _entropy_residual_abs(H_f, H_new, domain_invalid)
    refuse_flat = flat_derivative & (residual_at_alpha > dtype_eps(f))
    refused_step = refuse_flat | domain_invalid
    alpha_next = torch.where(flat_derivative | domain_invalid, alpha, alpha - delta)
    alpha_next, projected = project_alpha_positive_populations(
        f,
        f_eq,
        alpha_next,
        alpha_ref=alpha,
        floor=floor,
    )
    H_next, _ = calculate_entropy_alpha(f, f_eq, lattice_weights, alpha_next)
    next_invalid = entropy_population_domain_invalid(f, f_eq, alpha_next, floor=floor)
    residual_abs = _entropy_residual_abs(H_f, H_next, next_invalid)
    if not return_stats:
        return alpha_next
    return alpha_next, {
        "used_fallback_mask": flat_derivative,
        "refused_step_mask": refused_step,
        "domain_invalid_mask": domain_invalid,
        "projected_mask": projected,
        "residual_abs": residual_abs,
    }


# ------------------------------------------------------------------------------------ #
#  The isoentropy root without the cancellation
# ------------------------------------------------------------------------------------ #
#
# ``alpha`` is the nontrivial root of ``G(alpha) = H(f + alpha d) - H(f)``, ``d = feq - f``,
# ``H = sum f ln(f/w)``. Write ``g = f + alpha d``. Then, exactly,
#
#   H(g) - H(f) = alpha * D0 + sum f phi(g / f),   D0 = sum d (ln(f/w) + 1),
#   phi(y) = y ln y - y + 1  (>= 0, ~ (y-1)^2 / 2),
#
# so ``R(alpha) = D0 + (1/alpha) sum f phi(1 + alpha d / f) = G / alpha`` has every term of
# its sum positive and ``O(e^2)``: no difference of ``O(1)`` entropies. ``R`` is increasing
# (``phi(1 + alpha x) / alpha`` is the slope of a chord of a convex function), and dividing
# by ``alpha`` removes the trivial root ``alpha = 0`` that Newton on ``G`` can jump to.
# Near equilibrium (``f = feq (1 + e)``, ``sum feq e = 0``) its root is
#
#   alpha = 2 - S3 / (3 S2) + O(e^2),   S2 = sum d^2 / feq,   S3 = -sum d^3 / feq^2,
#
# (``e`` = the relative departure of the populations), which needs neither entropies nor
# the conserved moments of ``d``, whose rounding is what ``G`` and ``G'`` were made of.


@dataclass(frozen=True, slots=True)
class EntropyAlpha:
    """
    The path length of each cell, and how the solve found it.

    Args:
        alpha: The path length, shape ``(B, 1, *spatial)``.
        converged: Whether the step of the cell fell below the tolerance. A cell that the
            series resolved is always converged.
        iterations: The Newton iterations that each cell was still working for.
        step: The size of the last Newton step of each cell.
        projected: Whether a projection onto the positive populations changed the cell.
        iterations_run: The Newton iterations that the solve ran. Every cell that was
            still iterating went through each of them, and a converged cell does not
            move. The count is a multiple of :data:`~neurde.utils.newton.driver.CHUNK`
            unless the solve ran out of budget. It also differs when the solve first took
            the single iteration of a solve that sets cells aside.
    """

    alpha: torch.Tensor
    converged: torch.Tensor
    iterations: torch.Tensor
    step: torch.Tensor
    projected: torch.Tensor
    iterations_run: int


def _phi(x: torch.Tensor) -> torch.Tensor:
    """Compute ``phi(1 + x) = (1 + x) ln(1 + x) - x`` without the cancellation."""
    return (1.0 + x) * torch.log1p(x) - x


def entropy_alpha_start(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    lattice_weights: torch.Tensor,
    *,
    s2_series_max: float,
    floor: float,
) -> tuple[torch.Tensor, ...]:
    """
    Compute the series ``alpha`` of every cell and the start of the Newton iteration.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        lattice_weights: The lattice weights at the temperature of the cells.
        s2_series_max: The share of the density below which ``S2`` makes the series
            enough.
        floor: The positivity floor that the solver owns.

    Returns:
        A tuple of eight values:

        * ``alpha``: the series value, projected onto the positive populations.
        * ``projected``: whether the projection changed the cell.
        * ``converged``: where the series is enough, which is where ``S2`` is below
          ``s2_series_max`` times the density.
        * ``iterations``: zeros, as an int32 tensor.
        * ``step``: zeros.
        * ``d0``: ``sum d (ln f - ln w + 1)``, the slope of the entropy along the segment
          at ``alpha = 0``.
        * ``log_w``: the log of the lattice weights, shaped to broadcast.
        * ``all_resolved``: a scalar that is true when the series resolved every cell.
    """
    tiny = dtype_tiny(f)
    log_w = _broadcast_log_weights(lattice_weights, f)
    f_pos = f.clamp_min(tiny)
    feq_pos = f_eq.clamp_min(tiny)

    s2 = torch.zeros_like(f[:, :1])
    s3 = torch.zeros_like(f[:, :1])
    for f_c, feq_c, _ in population_channels(f_pos, feq_pos, log_w):
        d_c = feq_c - f_c
        s2 = s2 + (d_c * d_c / feq_c).sum(dim=1, keepdim=True)
        s3 = s3 - (d_c**3 / (feq_c * feq_c)).sum(dim=1, keepdim=True)
    series = torch.where(
        s2 > tiny,
        ELBM_BGK_ALPHA - s3 / (3.0 * s2.clamp_min(tiny)),
        torch.full_like(s2, ELBM_BGK_ALPHA),
    )
    bgk = torch.full_like(series, ELBM_BGK_ALPHA)
    alpha, projected = project_alpha_positive_populations(
        f, f_eq, series, alpha_ref=bgk, floor=floor
    )
    resolved = s2 <= s2_series_max * f.sum(dim=1, keepdim=True)
    d0 = torch.zeros_like(alpha)
    for f_c, feq_c, lw_c in population_channels(f_pos, feq_pos, log_w):
        d_c = feq_c - f_c
        d0 = d0 + (d_c * (torch.log(f_c) - lw_c + 1.0)).sum(dim=1, keepdim=True)
    return (
        alpha,
        projected,
        resolved,
        torch.zeros(alpha.shape, dtype=torch.int32, device=alpha.device),
        torch.zeros_like(alpha),
        d0,
        log_w,
        resolved.all(),
    )


def entropy_alpha_chunk(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    log_w: torch.Tensor,
    d0: torch.Tensor,
    alpha: torch.Tensor,
    projected: torch.Tensor,
    converged: torch.Tensor,
    iterations: torch.Tensor,
    step_size: torch.Tensor,
    *,
    num_iterations: int,
    tolerance: float,
    floor: float,
) -> tuple[torch.Tensor, ...]:
    """
    Run *num_iterations* Newton iterations on each cell that has not converged.

    The function does no device read. A converged cell is frozen, so an iteration after the
    last cell has converged changes nothing.

    Args:
        f: The populations.
        f_eq: The equilibrium of the populations.
        log_w: The log of the lattice weights, shaped to broadcast.
        d0: The slope of the entropy at ``alpha = 0``, from :func:`entropy_alpha_start`.
        alpha: The current path length.
        projected: Whether a projection changed the cell.
        converged: Whether the cell has converged.
        iterations: The iterations that each cell was still working for.
        step_size: The size of the last Newton step of each cell.
        num_iterations: The number of iterations to run.
        tolerance: The size of the Newton step in ``alpha`` below which a cell converges.
        floor: The positivity floor that the solver owns.

    Returns:
        A tuple of ``alpha``, ``projected``, ``converged``, ``iterations``, the step size
        and ``unfinished``. The last is a scalar tensor that counts the cells that have
        yet to converge.
    """
    tiny = dtype_tiny(f)
    derivative_floor = dtype_eps(f)
    f_pos = f.clamp_min(tiny)
    feq_pos = f_eq.clamp_min(tiny)
    for _ in range(num_iterations):
        active = ~converged
        residual = d0.clone()
        slope = torch.zeros_like(alpha)
        for f_c, feq_c, _ in population_channels(f_pos, feq_pos, log_w):
            d_c = feq_c - f_c
            x = (alpha * d_c / f_c).clamp_min(-1.0 + derivative_floor)
            chord = f_c * _phi(x)
            residual = residual + chord.sum(dim=1, keepdim=True) / alpha
            slope = slope + (
                (d_c * alpha * torch.log1p(x) - chord).sum(dim=1, keepdim=True)
                / (alpha * alpha)
            )
        flat = slope.abs() <= derivative_floor
        step = torch.where(flat, torch.zeros_like(residual), residual / slope)
        proposal, moved = project_alpha_positive_populations(
            f, f_eq, alpha - step, alpha_ref=alpha, floor=floor
        )
        alpha = torch.where(active, proposal, alpha)
        projected = projected | (active & moved)
        step_size = torch.where(active, step.abs(), step_size)
        iterations = iterations + active.to(torch.int32)
        converged = converged | (step.abs() <= tolerance)
    return alpha, projected, converged, iterations, step_size, (~converged).sum()


def entropy_alpha(
    f: torch.Tensor,
    f_eq: torch.Tensor,
    lattice_weights: torch.Tensor,
    *,
    s2_series_max: float,
    max_iterations: int,
    tolerance: float,
    floor: float,
    compact_min_cells: int = COMPACT_MIN_CELLS,
    compact_fraction: float = COMPACT_FRACTION,
) -> EntropyAlpha:
    """
    Compute the ELBM path length ``alpha`` of every cell, the isoentropy root.

    The nonequilibrium of a cell is ``S2 = sum (feq - f)^2 / feq``. A cell gets the series
    ``2 - S3 / (3 S2)`` if ``S2`` is below ``s2_series_max`` times its density. The other
    cells get a Newton iteration on the cancellation-free residual :math:`R`. It starts
    from the series. The function projects every ``alpha`` so that the mirror ``f + alpha (feq - f)`` stays
    positive.

    A cell is ``converged`` when its Newton step is below *tolerance*. A series cell always
    is. The inputs ``f`` and ``f_eq`` must be positive. The caller replaces ``alpha``
    where they are not.

    The function reads the device once for the series. It reads it once more for each
    chunk of Newton iterations (:func:`~neurde.utils.newton.driver.run_chunks`). A compiled
    chunk runs all of its iterations. A grid of at least *compact_min_cells* cells sets
    aside the cells that need no iteration before the first chunk. The series cells are
    most of the cells of a flow. The function also sets aside the cells that have
    converged, once fewer than *compact_fraction* of the cells it iterates are left. It
    computes the other cells alone. It lays them out as one row of populations per cell,
    and sums the populations in that order. A graph that is being recorded keeps the
    layout of the grid and iterates every cell.

    Args:
        f: The populations, shape ``(B, Q, *spatial)``.
        f_eq: The equilibrium of the populations, same shape as *f*.
        lattice_weights: The lattice weights at the temperature of the cells.
        s2_series_max: The share of the density below which the series is enough.
        max_iterations: The largest number of Newton iterations. The function uses at
            least one.
        tolerance: The size of the Newton step in ``alpha`` below which a cell converges.
        floor: The positivity floor that the solver owns.
        compact_min_cells: The smallest grid, in cells, that the function compacts.
        compact_fraction: The share of iterating cells below which the function compacts
            the cells that remain.

    Returns:
        The path length of each cell and the record of how the solve found it.
    """
    alpha, projected, converged, iterations, step_size, d0, log_w, resolved = fused(
        entropy_alpha_start
    )(
        f,
        f_eq,
        lattice_weights,
        s2_series_max=s2_series_max,
        floor=floor,
    )
    unfinished = int((~resolved).sum())
    if not unfinished:
        return EntropyAlpha(alpha, converged, iterations, step_size, projected, 0)

    budget = max(1, max_iterations)
    run = 0
    chunk_of = fused(entropy_alpha_chunk)
    n_cells = alpha.numel()
    graph = torch.is_grad_enabled() and (f.requires_grad or f_eq.requires_grad)
    by_cell = n_cells >= compact_min_cells and not graph
    state = (alpha, projected, converged, iterations, step_size)
    inputs = (f, f_eq, log_w, d0)
    if by_cell:
        state = tuple(_by_cell(x, f) for x in state)
        inputs = tuple(_by_cell(x, f) for x in inputs)

    def chunk(
        iterate: Cells, inputs: Cells, single: bool
    ) -> tuple[Cells, torch.Tensor]:
        nonlocal run
        size = min(1 if single else CHUNK, budget - run)
        alpha, projected, converged, iterations, step_size, unfinished = chunk_of(
            *inputs,
            *iterate,
            num_iterations=size,
            tolerance=tolerance,
            floor=floor,
        )
        run += size
        return (alpha, projected, converged, iterations, step_size), unfinished

    def settle(
        iterate: Cells,
        inputs: Cells,
        unfinished: torch.Tensor,
        single: bool,
        n_active: int,
    ) -> tuple[Cells, int, bool]:
        left = int(unfinished)
        return iterate, left, left == 0 or run >= budget

    state = run_chunks(
        chunk,
        settle,
        state,
        inputs,
        n_cells=n_cells,
        passes=budget,
        active_of=lambda state: ~state[2].squeeze(1),
        unfinished=unfinished,
        compact_min_cells=compact_min_cells if by_cell else n_cells + 1,
        compact_fraction=compact_fraction,
    )
    if by_cell:
        state = tuple(_on_grid(x, f) for x in state)
    alpha, projected, converged, iterations, step_size = state
    return EntropyAlpha(alpha, converged, iterations, step_size, projected, run)


def _by_cell(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """
    Lay out *x* as one row of ``C`` per cell.

    Args:
        x: The tensor, of shape ``(B, C, *spatial)`` or broadcastable to it.
        like: The populations, which give the batch and spatial shape.

    Returns:
        The rows, shape ``(B * prod(spatial), C)``.
    """
    channels = x.shape[1]
    whole = x.expand(like.shape[0], channels, *like.shape[2:])
    return whole.movedim(1, -1).reshape(-1, channels)


def _on_grid(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`_by_cell`."""
    return x.reshape(like.shape[0], *like.shape[2:], x.shape[1]).movedim(-1, 1)
