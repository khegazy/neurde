# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The maximum-entropy Newton solve (`neurde.equilibrium_closures.numeric.maxent_solve`):

the multipliers that make a Levermore equilibrium reproduce its target moments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pytest
import torch
from hypothesis import given
from neurde.equilibrium_closures.numeric.maxent_solve import (
    build_maxent_basis,
    maxent_newton_chunk,
    maxent_newton_solve,
)
from neurde.utils.tensor import dtype_tiny
from tests.support import strategies as st_k
from tests.support.contexts import CPU64
from tests.support.maxent import reference_newton
from tests.support.physics import lattice

_CPU = torch.device("cpu")


@pytest.mark.property
@given(
    density=st_k.finite_floats(0.5, 2.0),
    velocity=st_k.signed_tensor((1, 2), bound=0.12),
    temperature=st_k.finite_floats(0.2, 0.4),
    thermal=st_k.st.booleans(),
)
def test_maxent_newton_recovers_target_moments(
    density: float, velocity: torch.Tensor, temperature: float, thermal: bool
) -> None:
    """``feq @ basis`` equals the target moments, for the isothermal ``(rho, rho u)``
    target on the static weights and for the cv-scaled energy and enthalpy-flux target
    of the compressible closure (solved at unit density, then scaled by it)."""
    d2q9 = lattice("D2Q9")
    basis = build_maxent_basis(d2q9, CPU64)
    rho = torch.tensor([density], dtype=torch.float64)
    if thermal:
        temp = torch.tensor([temperature], dtype=torch.float64)
        energy = temp * 0.5 + 0.5 * velocity.square().sum(dim=1)
        enthalpy = energy + temp
        target = torch.cat(
            [(2.0 * energy).unsqueeze(1), 2.0 * velocity * enthalpy.unsqueeze(1)],
            dim=1,
        )
        weights = d2q9.weights(temp.reshape(1, 1, 1, 1))
        log_w = torch.log(weights[0, :, 0, 0].clamp_min(dtype_tiny(weights))).unsqueeze(
            0
        )
    else:
        target = torch.cat([rho.unsqueeze(1), rho.unsqueeze(1) * velocity], dim=1)
        log_w = torch.log(d2q9.static_weights.to(dtype=torch.float64))

    _, feq, stats, converged, cell_iters = maxent_newton_solve(
        log_w,
        basis,
        target,
        torch.zeros(1, 3, dtype=torch.float64),
        max_iterations=50,
        atol=1e-12,
        delta_clip=2.5,
        line_search_steps=8,
    )

    torch.testing.assert_close(feq @ basis, target, rtol=0, atol=1e-10)
    if thermal:
        torch.testing.assert_close(
            (feq * rho.unsqueeze(1)) @ basis,
            target * rho.unsqueeze(1),
            rtol=0,
            atol=1e-10,
        )
    assert stats.converged
    assert converged.all()
    assert stats.residual_cell_evals >= stats.iterations + 1  # one cell
    assert int(cell_iters.max()) == int(stats.iter_max)


def test_maxent_newton_lambda_clamp_bounds_multipliers() -> None:
    d2q9 = lattice("D2Q9")
    basis = build_maxent_basis(d2q9, CPU64)
    log_w = torch.log(d2q9.static_weights.to(dtype=torch.float64))
    target = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)

    lambdas, _, stats, _, _ = maxent_newton_solve(
        log_w,
        basis,
        target,
        torch.full((1, 3), 2e6, dtype=torch.float64),
        max_iterations=0,
        atol=1e-12,
        delta_clip=None,
        line_search_steps=0,
        lambda_clamp=1e6,
    )

    assert float(lambdas.abs().max()) <= 1e6
    assert stats.clamp_frac == 1.0


@pytest.mark.parametrize("atol", [1e-3, 1e-6])
def test_maxent_newton_zeroth_moment_is_exact_at_any_tolerance(atol: float) -> None:
    """
    The zeroth moment is what a collision relaxing toward the equilibrium conserves.

    (mass, or energy for ``G``); a loose ``atol`` leaves up to that much of it in
    ``feq @ basis``, and the relaxation turned it into drift (``2e-7`` of the energy per
    step at ``atol = 1e-6``). It is solved exactly whatever stopped the iteration.
    """
    d2q9 = lattice("D2Q9")
    basis = build_maxent_basis(d2q9, CPU64)
    temperature = torch.linspace(0.15, 0.25, 64, dtype=torch.float64)
    velocity = torch.stack(
        [0.05 * torch.sin(temperature * 40), 0.03 * temperature], dim=1
    )
    energy = temperature * 2.5 + 0.5 * velocity.square().sum(dim=1)
    target = torch.cat(
        [
            (2.0 * energy).unsqueeze(1),
            2.0 * velocity * (energy + temperature).unsqueeze(1),
        ],
        dim=1,
    )
    weights = d2q9.weights(temperature.reshape(-1, 1, 1, 1))
    log_w = torch.log(weights[:, :, 0, 0].clamp_min(dtype_tiny(weights)))

    _, feq, _, _, _ = maxent_newton_solve(
        log_w,
        basis,
        target,
        torch.zeros(64, 3, dtype=torch.float64),
        max_iterations=50,
        atol=atol,
        delta_clip=2.5,
        line_search_steps=8,
    )

    torch.testing.assert_close(feq @ basis[:, 0], target[:, 0], rtol=1e-14, atol=0)


def dense_moments(
    log_w: torch.Tensor, lambdas: torch.Tensor, basis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(feq @ basis, J)`` with ``J = sum_q feq_q basis_q basis_q^T``, the dense
    way."""
    feq = torch.exp(log_w + lambdas @ basis.T)
    return feq @ basis, torch.einsum("nq,qa,qb->nab", feq, basis, basis)


def a_problem(
    name: str, *, start: float, cells: int = 300, seed: int = 7
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(log_w, basis, target, init)``: moments of a velocity field of Mach ~0.2, and
    multipliers of size *start* to begin from (zero: a cold start)."""
    lat = lattice(name)
    basis = build_maxent_basis(lat, CPU64)
    generator = torch.Generator().manual_seed(seed)
    log_w = torch.log(lat.static_weights.to(torch.float64)).expand(cells, -1)
    rho = 0.5 + torch.rand(cells, 1, generator=generator, dtype=torch.float64)
    u = 0.5 * (torch.rand(cells, lat.D, generator=generator, dtype=torch.float64) - 0.5)
    init = start * torch.randn(
        cells, lat.D + 1, generator=generator, dtype=torch.float64
    )
    return log_w, basis, torch.cat([rho, rho * u], dim=1), init


@dataclass(frozen=True)
class Solve:
    """A solve's settings and the size of the multipliers it starts from."""

    start: float = 0.0
    max_iterations: int = 50
    atol: float = 1e-9
    delta_clip: float | None = None
    line_search_steps: int = 0
    jacobian_reg: float = 1e-14
    lambda_clamp: float | None = 1e6

    def options(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "start"}


SOLVES = {
    "cold": Solve(),
    "clipped": Solve(delta_clip=0.5),
    "one-trial": Solve(start=2.0, delta_clip=2.5, line_search_steps=1),
    "line-search": Solve(start=2.0, delta_clip=2.5, line_search_steps=8),
    "unclipped-line-search": Solve(start=1.0, line_search_steps=8),
    "two-trials-some-stuck": Solve(start=3.0, line_search_steps=2),
    "clamped": Solve(start=6.0, delta_clip=2.5, line_search_steps=8, lambda_clamp=5.0),
    "out-of-iterations": Solve(
        start=2.0, delta_clip=2.5, line_search_steps=8, max_iterations=3
    ),
}


NEVER_DROPS = {"compact_min_cells": 10**9}
DROPS_EVERY_FINISHED_CELL = {"compact_min_cells": 1, "compact_fraction": 1.0}


@pytest.mark.parametrize("drops", [NEVER_DROPS, DROPS_EVERY_FINISHED_CELL], ids=str)
@pytest.mark.parametrize("name", ["D1Q3", "D2Q9"])
@pytest.mark.parametrize("solve", SOLVES)
def test_the_solve_is_the_dense_per_cell_newton_solve(
    name: str, solve: str, drops: dict[str, Any]
) -> None:
    """The multipliers, the equilibrium, which cells converged and how many Newton steps
    each took are the dense oracle's (`tests/support/maxent.py`): a cell's iteration
    count is its own, whatever the others do, however the iterations are chunked and
    whether the cells that are done are set aside, and the cells the full step does not
    help are retried with smaller ones."""
    arm = SOLVES[solve]
    log_w, basis, target, init = a_problem(name, start=arm.start)

    lam, feq, stats, converged, iters = maxent_newton_solve(
        log_w, basis, target, init, **arm.options(), **drops
    )

    want_lam, want_feq, want_converged, want_iters = reference_newton(
        log_w, basis, target, init, **arm.options()
    )
    assert torch.equal(iters, want_iters)
    assert torch.equal(converged, want_converged)
    torch.testing.assert_close(lam, want_lam, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(feq, want_feq, rtol=1e-8, atol=1e-10)
    assert stats.converged == bool(want_converged.all())


def test_a_cell_the_full_step_does_not_help_is_tried_again_with_smaller_steps() -> None:
    """
    The line search starts at the full step for every cell; the retry is what the
    stalled ones get after.

    A start far from the solution has them.
    """
    arm = Solve(start=1.0, line_search_steps=8)
    log_w, basis, target, init = a_problem("D2Q9", start=arm.start)

    _, _, stats, converged, _ = maxent_newton_solve(
        log_w, basis, target, init, **arm.options()
    )

    assert stats.line_search_cell_evals > stats.iterations * 300, (
        "no cell was ever stalled"
    )
    assert bool(converged.all())


@pytest.mark.parametrize("name", ["D1Q3", "D2Q9", "D3Q27"])
def test_a_newton_iteration_is_the_regularized_dense_step(name: str) -> None:
    """One iteration, no clip and no line search: ``lambda - (J + reg I)^-1 r``."""
    log_w, basis, target, init = a_problem(name, start=0.3)
    reg = 1e-10
    moments = basis.shape[1]
    zeros = torch.zeros(init.shape[0], dtype=torch.bool)

    lam, *_ = maxent_newton_chunk(
        log_w, basis, target, init, zeros, zeros.to(torch.int32),
        1e-30, None, None, reg, reg, 1, (), False, 50,
    )  # fmt: skip

    mom, jacobian = dense_moments(log_w, init, basis)
    step = torch.linalg.solve(
        jacobian + reg * torch.eye(moments, dtype=torch.float64),
        (mom - target).unsqueeze(-1),
    ).squeeze(-1)
    torch.testing.assert_close(lam, init - step)


@pytest.mark.parametrize("name", ["D1Q3", "D2Q9", "D3Q27"])
def test_a_newton_iteration_survives_a_nearly_singular_jacobian(name: str) -> None:
    """Multipliers so far out that ``J`` spans 30 orders of magnitude (a dense LU of it
    fails as singular) still give a finite step: a pivot that roundoff makes non-
    positive is floored, not square-rooted into a NaN."""
    log_w, basis, target, init = a_problem(name, start=15.0)
    zeros = torch.zeros(init.shape[0], dtype=torch.bool)
    reg = 1e-10

    lam, *_ = maxent_newton_chunk(
        log_w, basis, target, init, zeros, zeros.to(torch.int32),
        1e-30, None, None, reg, reg, 1, (), False, 50,
    )  # fmt: skip

    assert bool(torch.isfinite(lam).all())


def test_a_cell_with_no_weight_left_steps_by_the_regularization_alone() -> None:
    """``J = 0`` (every channel underflowed) leaves ``reg I``: a finite step of the
    residual over ``reg``, not a NaN from a non-positive pivot."""
    lat = lattice("D2Q9")
    basis = build_maxent_basis(lat, CPU64)
    log_w = torch.full((3, lat.Q), -1e4, dtype=torch.float64)
    init = torch.zeros(3, 3, dtype=torch.float64)
    target = torch.ones(3, 3, dtype=torch.float64)
    zeros = torch.zeros(3, dtype=torch.bool)
    reg = 1e-8

    lam, *_ = maxent_newton_chunk(
        log_w, basis, target, init, zeros, zeros.to(torch.int32),
        1e-30, None, None, reg, reg, 1, (), False, 50,
    )  # fmt: skip

    torch.testing.assert_close(lam, target / reg)


def test_a_converged_cell_is_frozen_and_a_chunk_after_the_last_one_changes_nothing() -> (
    None
):
    arm = Solve(delta_clip=2.5, line_search_steps=8)
    log_w, basis, target, init = a_problem("D2Q9", start=arm.start)
    lam, _, _, converged, iters = maxent_newton_solve(
        log_w, basis, target, init, **arm.options()
    )
    assert bool(converged.all())
    zeros = torch.zeros_like(converged)

    again, still, count, _ = maxent_newton_chunk(
        log_w, basis, target, lam, converged | zeros, iters, 1e-9, 2.5, 1e6,
        1e-14, 1e-14, 3, (1.0,), False, 50,
    )  # fmt: skip

    assert torch.equal(again, lam) and torch.equal(count, iters)
    assert bool(still.all())


def test_setting_the_finished_cells_aside_is_less_work_for_the_same_answer() -> None:
    """A warm start leaves a few cells to iterate: the solve that drops the others
    computes fewer cells' iterations (the FLOP counters are summed over the cells an
    iteration computed) and returns what the one that keeps them returns."""
    arm = Solve(start=0.05, delta_clip=2.5, line_search_steps=8, atol=1e-12)
    log_w, basis, target, init = a_problem("D2Q9", start=arm.start, cells=2000)

    kept = maxent_newton_solve(
        log_w, basis, target, init, **arm.options(), **NEVER_DROPS
    )
    dropped = maxent_newton_solve(
        log_w, basis, target, init, **arm.options(), **DROPS_EVERY_FINISHED_CELL
    )

    assert dropped[2].newton_cell_bodies < kept[2].newton_cell_bodies
    assert dropped[2].line_search_cell_evals < kept[2].line_search_cell_evals
    assert kept[2].iterations == dropped[2].iterations
    for want, got in zip(kept[:2], dropped[:2], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-11)
    assert torch.equal(kept[3], dropped[3])
    assert torch.equal(kept[4], dropped[4])
