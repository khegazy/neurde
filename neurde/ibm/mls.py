# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The one-sided moving-least-squares (MLS) transfer of the continuum IBM.

The file builds the fluid-only MLS kernels of [@Bale2021; @Bhalla2021]. The registered
``DeltaKernel`` is only the compact window ``W_j``. The interpolate and spread weights
are the MLS shape functions ``psi_j``. They reproduce a local polynomial basis on the
stencil of the fluid half-space.

When ``bound_weights`` is true, Problem D [@Bhalla2021, Eq. 22] repairs negative or out-of-bound shape functions::

    min  ½ Ψᵀ W_R⁻¹ Ψ
    s.t. A Ψ = p,   Ψ_L ≤ Ψ ≤ Ψ_U

SciPy ``trust-constr`` solves it, in the role of MATLAB ``quadprog``. The unconstrained
MLS is recovered when the bounds are inactive. The equalities and the bounds can be
jointly infeasible (Case 4 of [@Bhalla2021] on a shallow fluid half-space). Then a
quadratic-penalty continuation keeps the same objective and the hard bounds. If the
admissible set is nonempty but the QP solvers fail, the code treats that as a bug and
raises.

The functions are vectorized over markers and stencil combinations. The layout keeps the
combination order with a boolean mask and does no per-marker compaction. The bounded
repair runs per marker on the CPU, only for the markers that violate the bounds.

``forcing`` imports this file lazily inside its transfers, because ``mls`` imports the
stencil functions of ``forcing``. ``manager`` builds the stencil, ``weights`` reads its
shape functions, and ``obstacles.immersed`` stores it. The file is separate because it
carries the SciPy solvers, which the product-kernel transfers do not need.

References:
- [@Bale2021]: the one-sided MLS direct-forcing kernels.
- [@Bhalla2021]: constrained QP / bounded-weight framing.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, minimize
from torch import Tensor

from neurde.constants import (
    MLS_KERNEL_SUPPORT_SLACK,
    MLS_PROBLEM_D_FEASIBILITY_COST_ATOL,
    MLS_PROBLEM_D_LBFGS_FTOL,
    MLS_PROBLEM_D_LBFGS_GTOL,
    MLS_PROBLEM_D_LBFGS_MAXITER,
    MLS_PROBLEM_D_MOMENT_NORM_ATOL,
    MLS_PROBLEM_D_PENALTY_MU,
    MLS_PROBLEM_D_SLSQP_FTOL,
    MLS_PROBLEM_D_SLSQP_MAXITER,
    MLS_PROBLEM_D_SOLVER_BOUND_SLACK,
    MLS_PROBLEM_D_TRUST_BARRIER_TOL,
    MLS_PROBLEM_D_TRUST_GTOL,
    MLS_PROBLEM_D_TRUST_MAXITER,
    MLS_PROBLEM_D_TRUST_XTOL,
    MLS_SHEPARD_COND_MAX,
)
from neurde.ibm.delta import (
    DeltaKernel,
    get_delta_kernel,
)
from neurde.ibm.forcing import (
    axis_weights,
    onesided_mask,
)
from neurde.utils.tensor import dtype_eps, dtype_tiny, tensor_to_numpy


@dataclass
class MlsStencil:
    """
    The MLS neighbours of each marker on the fluid half-space, in combination order.

    Args:
        indices: The wrapped lattice indices, shape ``(N, K, D)``, int64.
        weights: The shape functions ``psi``, shape ``(N, K)``. They are 0 where
            ``mask`` is false.
        mask: The boolean mask of the valid neighbours, shape ``(N, K)``.
        basis: The polynomial basis, ``constant`` or ``linear``.
    """

    indices: Tensor
    weights: Tensor
    mask: Tensor
    basis: str


def _bound_slack(t: Tensor) -> Tensor:
    """Roundoff slack for ψ box comparisons on the Torch MLS path."""
    return t.new_tensor(dtype_eps(t))


def _problem_d_eps() -> float:
    """Machine epsilon for the float64 NumPy stack of Problem D."""
    return dtype_eps(torch.float64)


def _amin_sentinel(t: Tensor) -> Tensor:
    return t.new_tensor(torch.finfo(t.dtype).max)


def _amax_sentinel(t: Tensor) -> Tensor:
    return t.new_tensor(-torch.finfo(t.dtype).max)


def _basis_dim(dim: int, basis: str) -> int:
    b = basis.lower()
    if b == "constant":
        return 1
    if b == "linear":
        return 1 + dim
    raise ValueError(f"mls basis must be constant | linear, got {basis!r}")


def _poly_batch(dx: Tensor, *, basis: str) -> Tensor:
    """
    Return the polynomial rows ``p(x-X)`` of the basis for each neighbour.

    Args:
        dx: The local coordinates ``x - X`` of the neighbours, shape ``(N, K, D)``.
        basis: The polynomial basis, ``constant`` or ``linear``.

    Returns:
        The rows, shape ``(N, K, n_basis)``.
    """
    n_mark, k_max, dim = dx.shape[0], dx.shape[1], dx.shape[2]
    device, dtype = dx.device, dx.dtype
    if basis.lower() == "constant":
        return torch.ones(n_mark, k_max, 1, device=device, dtype=dtype)
    out = torch.ones(n_mark, k_max, 1 + dim, device=device, dtype=dtype)
    out[..., 1:] = dx
    return out


def _shift_nonnegative_batch(psi: Tensor, valid: Tensor) -> Tensor:
    """
    Repair the positivity of the shape functions by a shift, as a last resort.

    The repair shifts the valid neighbours by ``-min(ψ,0)`` and restores ``Σψ=1``. It
    breaks the higher moment conditions. The caller uses it only when Problem D returns
    a nonfinite vector, which does not happen in normal use.

    Args:
        psi: The shape functions, shape ``(N, K)``.
        valid: The boolean mask of the valid neighbours, shape ``(N, K)``.

    Returns:
        The repaired shape functions, shape ``(N, K)``.
    """
    floor = _bound_slack(psi)
    mn = torch.where(valid, psi, _amin_sentinel(psi)).amin(dim=-1)
    need = mn < -floor
    shifted = torch.where(valid, psi - mn.unsqueeze(-1), psi.new_zeros(()))
    denom = torch.maximum(shifted.sum(dim=-1), floor)
    shifted = shifted / denom.unsqueeze(-1)
    out = torch.where(need.unsqueeze(-1), shifted, psi)
    return torch.where(valid, out, psi.new_zeros(()))


def _moment_feasibility_residual(
    P: np.ndarray,
    p0: np.ndarray,
    *,
    psi_min: float,
    psi_max: float | None,
) -> float:
    """
    Return the least-squares residual ``‖AΨ − p‖²`` under box bounds.

    The residual serves diagnosis only. A residual of zero, to roundoff, means that the
    equality and bound set of Problem D is nonempty.

    Args:
        P: The polynomial rows of the valid neighbours, shape ``(K, B)``.
        p0: The target moments, shape ``(B,)``.
        psi_min: The lower bound of the shape functions.
        psi_max: The upper bound. ``None`` means no upper bound.

    Returns:
        The cost of the bounded least-squares fit.
    """
    hi = np.inf if psi_max is None else psi_max
    res = lsq_linear(P.T, p0, bounds=(psi_min, hi), method="bvls")
    return float(res.cost)


def _solve_problem_d_trust_constr(
    P: np.ndarray,
    W: np.ndarray,
    p0: np.ndarray,
    x0: np.ndarray,
    *,
    psi_min: float,
    psi_max: float | None,
) -> tuple[np.ndarray, bool, float]:
    """
    Solve the hard Problem D with SciPy ``trust-constr``.

    The solver plays the role of MATLAB ``quadprog``.

    Args:
        P: The polynomial rows of the valid neighbours, shape ``(K, B)``.
        W: The window weights, shape ``(K,)``.
        p0: The target moments, shape ``(B,)``.
        x0: The start vector, shape ``(K,)``.
        psi_min: The lower bound of the shape functions.
        psi_max: The upper bound. ``None`` means no upper bound.

    Returns:
        The shape functions ``psi``, a flag that is true when the solver succeeded
        within the bounds, and the moment residual.
    """
    w_inv = 1.0 / W
    hi = np.inf if psi_max is None else psi_max
    lo = psi_min

    def fun(x: np.ndarray) -> float:
        return float(0.5 * np.sum(x * x * w_inv))

    def jac(x: np.ndarray) -> np.ndarray:
        return x * w_inv

    def hess(x: np.ndarray) -> np.ndarray:
        return np.diag(w_inv)

    x0c = np.clip(x0, lo, hi if np.isfinite(hi) else None)
    result = minimize(
        fun,
        x0c,
        method="trust-constr",
        jac=jac,
        hess=hess,
        constraints=[LinearConstraint(P.T, p0, p0)],
        bounds=Bounds(lo, hi),
        options={
            "gtol": MLS_PROBLEM_D_TRUST_GTOL,
            "xtol": MLS_PROBLEM_D_TRUST_XTOL,
            "barrier_tol": MLS_PROBLEM_D_TRUST_BARRIER_TOL,
            "maxiter": MLS_PROBLEM_D_TRUST_MAXITER,
            "verbose": 0,
        },
    )
    psi = np.asarray(result.x, dtype=np.float64).reshape(-1)
    mom = float(np.linalg.norm(P.T @ psi - p0))
    bnd = MLS_PROBLEM_D_SOLVER_BOUND_SLACK
    in_bounds = bool(np.all(psi >= lo - bnd)) and (
        True if not np.isfinite(hi) else bool(np.all(psi <= hi + bnd))
    )
    ok = bool(result.success) and in_bounds and bool(np.all(np.isfinite(psi)))
    return psi, ok, mom


def _solve_problem_d_slsqp(
    P: np.ndarray,
    W: np.ndarray,
    p0: np.ndarray,
    x0: np.ndarray,
    *,
    psi_min: float,
    psi_max: float | None,
) -> tuple[np.ndarray, bool, float]:
    """Same Problem D with SLSQP (retry when trust-constr fails on a feasible set)."""
    w_inv = 1.0 / W
    hi = np.inf if psi_max is None else psi_max
    lo = psi_min

    def fun(x: np.ndarray) -> float:
        return float(0.5 * np.sum(x * x * w_inv))

    def jac(x: np.ndarray) -> np.ndarray:
        return x * w_inv

    cons = {
        "type": "eq",
        "fun": lambda x: P.T @ x - p0,
        "jac": lambda x: P.T,
    }
    bounds = [(lo, None if not np.isfinite(hi) else hi) for _ in range(W.shape[0])]
    x0c = np.clip(x0, lo, hi if np.isfinite(hi) else None)
    result = minimize(
        fun,
        x0c,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=cons,
        options={
            "ftol": MLS_PROBLEM_D_SLSQP_FTOL,
            "maxiter": MLS_PROBLEM_D_SLSQP_MAXITER,
            "disp": False,
        },
    )
    psi = np.asarray(result.x, dtype=np.float64).reshape(-1)
    mom = float(np.linalg.norm(P.T @ psi - p0))
    bnd = MLS_PROBLEM_D_SOLVER_BOUND_SLACK
    in_bounds = bool(np.all(psi >= lo - bnd)) and (
        True if not np.isfinite(hi) else bool(np.all(psi <= hi + bnd))
    )
    ok = (
        bool(result.success)
        and in_bounds
        and mom < MLS_PROBLEM_D_MOMENT_NORM_ATOL
        and bool(np.all(np.isfinite(psi)))
    )
    return psi, ok, mom


def _solve_problem_d_infeasible_penalty(
    P: np.ndarray,
    W: np.ndarray,
    p0: np.ndarray,
    x0: np.ndarray,
    *,
    psi_min: float,
    psi_max: float | None,
    mu: float = MLS_PROBLEM_D_PENALTY_MU,
) -> tuple[np.ndarray, bool]:
    """
    Solve Problem D by quadratic penalty when the equalities and bounds are empty.

    The method is a continuation. The function still minimizes ``½ Ψᵀ W⁻¹ Ψ``. It adds a
    large penalty on ``‖AΨ − p‖`` under hard box bounds, with L-BFGS-B. This matches
    Case 4 of [@Bhalla2021]: the bounds hold and the moment residual is accepted. It is not a
    different primary problem and is not a pure ``lsq_linear``.

    Args:
        P: The polynomial rows of the valid neighbours, shape ``(K, B)``.
        W: The window weights, shape ``(K,)``.
        p0: The target moments, shape ``(B,)``.
        x0: The start vector, shape ``(K,)``.
        psi_min: The lower bound of the shape functions.
        psi_max: The upper bound. ``None`` means no upper bound.
        mu: The penalty weight.

    Returns:
        The shape functions ``psi`` and a flag that is true when they are finite.
    """
    w_inv = 1.0 / W
    hi = np.inf if psi_max is None else psi_max
    lo = psi_min

    def fun(x: np.ndarray) -> float:
        r = P.T @ x - p0
        return float(0.5 * np.sum(x * x * w_inv) + 0.5 * mu * np.sum(r * r))

    def jac(x: np.ndarray) -> np.ndarray:
        r = P.T @ x - p0
        return x * w_inv + mu * (P @ r)

    bounds = [(lo, None if not np.isfinite(hi) else hi) for _ in range(W.shape[0])]
    x0c = np.clip(x0, lo, hi if np.isfinite(hi) else None)
    result = minimize(
        fun,
        x0c,
        method="L-BFGS-B",
        jac=jac,
        bounds=bounds,
        options={
            "ftol": MLS_PROBLEM_D_LBFGS_FTOL,
            "gtol": MLS_PROBLEM_D_LBFGS_GTOL,
            "maxiter": MLS_PROBLEM_D_LBFGS_MAXITER,
        },
    )
    psi = np.asarray(result.x, dtype=np.float64).reshape(-1)
    psi = np.clip(psi, lo, hi if np.isfinite(hi) else None)
    ok = bool(np.all(np.isfinite(psi)))
    return psi, ok


def _solve_problem_d(
    P: np.ndarray,
    W: np.ndarray,
    p0: np.ndarray,
    psi0: np.ndarray,
    *,
    psi_min: float,
    psi_max: float | None,
) -> tuple[np.ndarray, bool]:
    """
    Solve Problem D [@Bhalla2021] on the valid support of one marker.

    The problem is [@Bhalla2021, Eq. 22]. The shapes are ``P`` ``(K, B)``, ``W`` and ``psi0`` ``(K,)``, and ``p0`` ``(B,)``::

        min  ½ Ψᵀ diag(1/W) Ψ
        s.t. Pᵀ Ψ = p0
             ψ_min ≤ Ψ ≤ ψ_max

    SciPy ``trust-constr`` solves it, in the role of ``quadprog``. If the equality and
    bound set is nonempty but the first solver fails, the function retries with SLSQP. A
    feasibility diagnostic can show that the set is empty (Case 4 of [@Bhalla2021] on a shallow
    half-space). Only then a quadratic-penalty continuation keeps the same objective and
    the hard bounds.

    Args:
        P: The polynomial rows of the valid neighbours, shape ``(K, B)``.
        W: The window weights, shape ``(K,)``.
        p0: The target moments, shape ``(B,)``.
        psi0: The unconstrained MLS shape functions, shape ``(K,)``.
        psi_min: The lower bound of the shape functions.
        psi_max: The upper bound. ``None`` means no upper bound.

    Returns:
        The shape functions ``psi`` and a flag that is true when the solve succeeded.

    Raises:
        RuntimeError: If the admissible set is nonempty and both ``trust-constr`` and
            SLSQP fail. This is a solver bug.
    """
    k = W.shape[0]
    if k == 0:
        return np.zeros(0, dtype=np.float64), True
    P = np.asarray(P, dtype=np.float64).reshape(k, -1)
    W = np.maximum(np.asarray(W, dtype=np.float64).reshape(k), dtype_eps(torch.float64))
    p0 = np.asarray(p0, dtype=np.float64).reshape(-1)
    psi0 = np.asarray(psi0, dtype=np.float64).reshape(k)
    lo = psi_min
    hi = None if psi_max is None else psi_max
    hi_cmp = np.inf if hi is None else hi
    slack = _problem_d_eps()

    # Inactive inequalities → unconstrained MLS is the Problem D solution.
    if np.all(psi0 >= lo - slack) and np.all(psi0 <= hi_cmp + slack):
        return psi0.copy(), True

    feas_cost = _moment_feasibility_residual(P, p0, psi_min=lo, psi_max=hi)
    feasible = feas_cost < MLS_PROBLEM_D_FEASIBILITY_COST_ATOL

    if not feasible:
        # Empty admissible set (typical strict ψ≥0 + linear basis on a shallow
        # fluid half-space, Case 4 of [@Bhalla2021]). Do not call hard equality solvers:
        # trust-constr can return bound-violating points on infeasible QPs.
        psi_pen, ok_pen = _solve_problem_d_infeasible_penalty(
            P, W, p0, psi0, psi_min=lo, psi_max=hi
        )
        return psi_pen, ok_pen

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        psi, ok, _mom = _solve_problem_d_trust_constr(
            P, W, p0, psi0, psi_min=lo, psi_max=hi
        )
    if ok:
        return psi, True

    # Admissible set nonempty: trust-constr failure is a solver issue — retry.
    psi2, ok2, mom2 = _solve_problem_d_slsqp(P, W, p0, psi0, psi_min=lo, psi_max=hi)
    if ok2:
        return psi2, True
    raise RuntimeError(
        "Bhalla Problem D is feasible (moment residual under bounds "
        f"~{feas_cost:.3e}) but both trust-constr and SLSQP failed "
        f"(last |AΨ−p|={mom2:.3e}, ψ∈[{psi2.min():.4g},{psi2.max():.4g}], "
        f"bounds=[{lo},{hi}]). Unconstrained MLS was "
        f"ψ∈[{psi0.min():.4g},{psi0.max():.4g}]. This is a solver bug, "
        "not an expected Case 4 residual."
    )


def _bounded_qp_batch(
    psi: Tensor,
    valid: Tensor,
    W: Tensor,
    P: Tensor,
    p0: Tensor,
    *,
    psi_min: float = 0.0,
    psi_max: float | None = None,
) -> Tensor:
    """Apply Problem D [@Bhalla2021] on markers beyond ``[psi_min, psi_max]``."""
    lo = psi_min
    hi = None if psi_max is None else psi_max
    slack = _bound_slack(psi)
    mn = torch.where(valid, psi, _amin_sentinel(psi)).amin(dim=-1)
    mx = torch.where(valid, psi, _amax_sentinel(psi)).amax(dim=-1)
    need = mn < (lo - slack)
    if hi is not None:
        need = need | (mx > (hi + slack))
    if not bool(need.any()):
        return psi

    out = psi.clone()
    need_idx = torch.nonzero(need, as_tuple=False).reshape(-1).tolist()
    psi_np = tensor_to_numpy(psi)
    valid_np = tensor_to_numpy(valid)
    W_np = tensor_to_numpy(W)
    P_np = tensor_to_numpy(P)
    p0_np = tensor_to_numpy(p0)
    failed: list[int] = []
    for mi in need_idx:
        mask = valid_np[mi]
        if not bool(mask.any()):
            continue
        Psi_k, ok = _solve_problem_d(
            P_np[mi, mask, :],
            W_np[mi, mask],
            p0_np[mi],
            psi_np[mi, mask],
            psi_min=lo,
            psi_max=hi,
        )
        if not ok:
            failed.append(int(mi))
            continue
        row = np.zeros(psi_np.shape[1], dtype=np.float64)
        row[mask] = Psi_k
        out[mi] = torch.as_tensor(row, device=psi.device, dtype=psi.dtype)

    if failed:
        fail_mask = torch.zeros(psi.shape[0], dtype=torch.bool, device=psi.device)
        fail_mask[torch.as_tensor(failed, device=psi.device, dtype=torch.long)] = True
        repaired = _shift_nonnegative_batch(psi, valid)
        out = torch.where(fail_mask.unsqueeze(-1), repaired, out)
    return torch.where(valid, out, psi.new_zeros(()))


def build_mls_stencil(
    positions: Tensor,
    normals: Tensor,
    *,
    spatial_grid: tuple[int, ...],
    kernel: DeltaKernel | str | None = None,
    basis: str = "linear",
    bound_weights: bool = False,
    psi_min: float = 0.0,
    psi_max: float | None = None,
) -> MlsStencil:
    """
    Build the one-sided MLS shape functions of each marker, vectorized over markers.

    The neighbours lie in the window support and on the fluid half-space
    ``(x - X)·n >= 0``. The window weights are the separable product of ``phi``.

    A linear basis needs at least two fluid layers along the wall normal. When the
    requested kernel has ``support < 2``, the MLS window becomes ``peskin_4``, as in
    [@Bale2021]: ``phi`` is only ``W`` and not the final ``psi``. When the fluid stencil is
    rank-deficient for the polynomial basis, the function falls back to Shepard weights,
    renormalized on the half-space.

    When ``bound_weights`` is true, Problem D [@Bhalla2021] (moments and box bounds) repairs
    the markers that violate ``[psi_min, psi_max]``. Problem D raises a ``RuntimeError``
    when it is feasible and both solvers fail. The default ``psi_min = 0`` matches the
    positivity of Case 4 of [@Bhalla2021].

    Args:
        positions: The marker coordinates, shape ``(N, D)``, in lattice units.
        normals: The outward unit normals of the markers (solid to fluid), shape
            ``(N, D)``.
        spatial_grid: The periodic Eulerian grid. Its length must be ``D``.
        kernel: The delta kernel that gives the window, its name, or ``None`` for the
            default.
        basis: The polynomial basis, ``constant`` or ``linear``. The comparison ignores
            case.
        bound_weights: Whether to repair the shape functions that violate the bounds.
        psi_min: The lower bound of the shape functions. The default is 0.
        psi_max: The upper bound of the shape functions. ``None`` means no upper bound.

    Returns:
        The stencil.

    Raises:
        ValueError: If ``positions`` is not 2D, if ``spatial_grid`` has a length other
            than ``D``, if ``normals`` does not match ``positions``, or if ``basis`` is
            not valid.
    """
    k_req = get_delta_kernel(kernel)
    basis_l = basis.lower()
    if basis_l == "linear" and k_req.support < 2.0 - MLS_KERNEL_SUPPORT_SLACK:
        k = get_delta_kernel("peskin_4")
    else:
        k = k_req
    if positions.ndim != 2:
        raise ValueError(f"positions must be (N, D), got {tuple(positions.shape)}")
    dim = positions.shape[-1]
    if len(spatial_grid) != dim:
        raise ValueError(
            f"spatial_grid length {len(spatial_grid)} != position dim {dim}"
        )
    if normals.shape != positions.shape:
        raise ValueError(
            f"normals must match positions {tuple(positions.shape)}, "
            f"got {tuple(normals.shape)}"
        )
    n_basis = _basis_dim(dim, basis_l)
    n_mark = positions.shape[0]
    width = k.stencil_width
    device = positions.device
    dtype = positions.dtype
    floor = _bound_slack(positions)
    cond_reg = positions.new_tensor(dtype_tiny(positions))

    bases, axis_w = axis_weights(positions, k)
    combos = list(product(range(width), repeat=dim))
    k_max = len(combos)

    # Stack combo tensors: (N, K), (N, K, D)
    w_stack = torch.ones(n_mark, k_max, device=device, dtype=dtype)
    side_stack = torch.zeros(n_mark, k_max, device=device, dtype=torch.bool)
    idx_stack = torch.zeros(n_mark, k_max, dim, device=device, dtype=torch.int64)
    unwrapped = torch.zeros(n_mark, k_max, dim, device=device, dtype=dtype)
    for ci, combo in enumerate(combos):
        w = torch.ones(n_mark, device=device, dtype=dtype)
        for d, j in enumerate(combo):
            w = w * axis_w[d][:, j]
            idx_stack[:, ci, d] = torch.remainder(bases[d] + j, spatial_grid[d])
            unwrapped[:, ci, d] = (bases[d] + j).to(dtype=dtype)
        w_stack[:, ci] = w
        side_stack[:, ci] = onesided_mask(
            bases=bases, combo=combo, positions=positions, normals=normals
        )

    valid = side_stack & (w_stack > floor)
    w_eff = torch.where(valid, w_stack, w_stack.new_zeros(()))
    n_valid = valid.sum(dim=-1)

    dx = unwrapped - positions.unsqueeze(1)
    P = _poly_batch(dx, basis=basis_l)  # (N, K, B)
    # A = P^T diag(W) P  → (N, B, B)
    A = torch.einsum("nkb,nk,nkc->nbc", P, w_eff, P)

    eye = torch.eye(n_basis, device=device, dtype=dtype)
    # Condition number; singular / empty stencils → Shepard fallback.
    with torch.no_grad():
        # Avoid cond on empty/zero A (all-invalid markers).
        A_for_cond = A + eye.unsqueeze(0) * cond_reg
        cond = torch.linalg.cond(A_for_cond)
    shepard_cond = positions.new_tensor(MLS_SHEPARD_COND_MAX)
    fallback = (n_valid < n_basis) | (cond > shepard_cond) | torch.isnan(cond)

    p0 = torch.zeros(n_mark, n_basis, device=device, dtype=dtype)
    p0[:, 0] = 1.0
    A_safe = torch.where(fallback.view(n_mark, 1, 1), eye.expand(n_mark, -1, -1), A)
    alpha = torch.linalg.solve(A_safe, p0)
    psi_mls = w_eff * torch.einsum("nkb,nb->nk", P, alpha)

    w_sum = torch.maximum(w_eff.sum(dim=-1), floor)
    psi_shepard = w_eff / w_sum.unsqueeze(-1)
    psi = torch.where(fallback.unsqueeze(-1), psi_shepard, psi_mls)
    psi = torch.where(valid, psi, psi.new_zeros(()))

    if bound_weights:
        psi = _bounded_qp_batch(
            psi,
            valid,
            w_eff,
            P,
            p0,
            psi_min=psi_min,
            psi_max=None if psi_max is None else psi_max,
        )

    return MlsStencil(
        indices=idx_stack,
        weights=psi,
        mask=valid,
        basis=basis_l,
    )


def interpolate_mls(
    field: Tensor,
    stencil: MlsStencil,
) -> Tensor:
    """
    Interpolate a field with a precomputed MLS stencil.

    Args:
        field: The Eulerian field, shape ``(B, C, *spatial)``.
        stencil: The MLS stencil of the markers.

    Returns:
        The values at the markers, shape ``(B, C, N)``.

    Raises:
        ValueError: If ``field`` has fewer than 3 dimensions or the stencil dimension
            differs from the spatial rank of ``field``.
        NotImplementedError: If the field is not 2D or 3D in space.
    """
    if field.ndim < 3:
        raise ValueError(f"field must be (B, C, *spatial), got ndim={field.ndim}")
    dim = field.ndim - 2
    if stencil.indices.shape[-1] != dim:
        raise ValueError(
            f"stencil dim {stencil.indices.shape[-1]} != field spatial dim {dim}"
        )
    idx = stencil.indices
    w = stencil.weights.to(dtype=field.dtype)
    m = stencil.mask.to(dtype=field.dtype)
    # Advanced indexing: (B, C, N, K)
    if dim == 2:
        vals = field[:, :, idx[..., 0], idx[..., 1]]
    elif dim == 3:
        vals = field[:, :, idx[..., 0], idx[..., 1], idx[..., 2]]
    else:
        raise NotImplementedError(f"MLS interpolate supports 2D/3D, got D={dim}")
    return (vals * w.unsqueeze(0).unsqueeze(0) * m.unsqueeze(0).unsqueeze(0)).sum(
        dim=-1
    )


def spread_mls(
    marker_values: Tensor,
    delta_s: Tensor,
    stencil: MlsStencil,
    *,
    spatial_grid: tuple[int, ...],
    batch: int = 1,
) -> Tensor:
    """
    Spread marker values with a precomputed MLS stencil.

    Args:
        marker_values: The values on the markers, shape ``(B, C, N)``.
        delta_s: The weight ``Δs`` of each marker, shape ``(N,)``.
        stencil: The MLS stencil of the markers.
        spatial_grid: The periodic Eulerian grid ``(nx[, ny[, nz]])``.
        batch: The batch size of the result. The default is 1.

    Returns:
        The spread field, shape ``(batch, C, *spatial_grid)``.

    Raises:
        ValueError: If ``marker_values`` is not rank 3 or ``spatial_grid`` does not
            match the stencil.
        NotImplementedError: If the grid is not 2D or 3D.
    """
    if marker_values.ndim != 3:
        raise ValueError(
            f"marker_values must be (B, C, N), got {tuple(marker_values.shape)}"
        )
    dim = len(spatial_grid)
    if stencil.indices.shape[-1] != dim:
        raise ValueError(
            f"spatial_grid {spatial_grid} incompatible with stencil dim "
            f"{stencil.indices.shape[-1]}"
        )
    device = marker_values.device
    dtype = marker_values.dtype
    channels = marker_values.shape[1]
    n_mark = marker_values.shape[2]
    k_max = stencil.weights.shape[1]
    out = torch.zeros(batch, channels, *spatial_grid, device=device, dtype=dtype)

    ds = delta_s.to(dtype=dtype).reshape(n_mark)
    w = stencil.weights.to(dtype=dtype) * ds.unsqueeze(-1)  # (N, K)
    w = torch.where(stencil.mask, w, w.new_zeros(()))
    # contrib (B, C, N, K)
    contrib = marker_values.unsqueeze(-1) * w.view(1, 1, n_mark, k_max)

    idx = stencil.indices
    out_flat = out.reshape(batch, channels, -1)
    if dim == 2:
        _, ny = spatial_grid[0], spatial_grid[1]
        flat = (
            (idx[..., 0] * ny + idx[..., 1])
            .reshape(1, 1, -1)
            .expand(batch, channels, -1)
        )
    elif dim == 3:
        _, ny, nz = (
            spatial_grid[0],
            spatial_grid[1],
            spatial_grid[2],
        )
        flat = (
            (idx[..., 0] * (ny * nz) + idx[..., 1] * nz + idx[..., 2])
            .reshape(1, 1, -1)
            .expand(batch, channels, -1)
        )
    else:
        raise NotImplementedError(f"MLS spread supports 2D/3D, got D={dim}")
    out_flat.scatter_add_(2, flat, contrib.reshape(batch, channels, -1))
    return out
