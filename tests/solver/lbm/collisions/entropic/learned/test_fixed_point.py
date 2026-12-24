# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The native DEQ fixed-point solver
(`neurde.solver.lbm.collisions.entropic.learned.fixed_point`):

the solution of a map whose fixed point is known, the implicit gradient against its
closed form, and the way a batch of independent samples is treated.
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from neurde.config.collisions.entropic.learned.native_deq import DEQSolverConfig
from neurde.solver.lbm.collisions.entropic.learned.fixed_point import broyden, solve

B, D = 3, 6


def contraction(radius: float = 0.7) -> torch.Tensor:
    """A batch of matrices of spectral norm ``radius``: the affine map ``W y + b`` has
    the fixed point ``(I - W)^-1 b``."""
    generator = torch.Generator().manual_seed(0)
    W = torch.randn(B, D, D, generator=generator, dtype=torch.float64)
    return radius * W / torch.linalg.matrix_norm(W, ord=2)[:, None, None]


def config(**params: object) -> DEQSolverConfig:
    return DEQSolverConfig.model_validate(
        {
            "max_iterations": 2 * D + 2,
            "tol": 1e-12,
            "damping": 1.0,
            "adjoint_max_iterations": 2 * D + 2,
            "adjoint_tol": 1e-12,
            **params,
        }
    )


def test_broyden_solves_an_affine_map_exactly_in_at_most_twice_the_dimension_steps() -> (
    None
):
    W = contraction()
    b = torch.randn(B, D, dtype=torch.float64)

    found = broyden(
        lambda y: (W @ y[..., None])[..., 0] + b,
        torch.zeros(B, D, dtype=torch.float64),
        max_iterations=2 * D + 2,
        tol=1e-12,
        check_every=1,
    )

    expected = torch.linalg.solve(torch.eye(D, dtype=torch.float64) - W, b)
    torch.testing.assert_close(found.solution, expected, atol=1e-9, rtol=0.0)
    assert found.steps.max() <= 2 * D


def test_a_start_at_the_solution_takes_no_step() -> None:
    W = contraction()
    b = torch.randn(B, D, dtype=torch.float64)
    expected = torch.linalg.solve(torch.eye(D, dtype=torch.float64) - W, b)

    found = broyden(
        lambda y: (W @ y[..., None])[..., 0] + b,
        expected,
        max_iterations=5,
        tol=1e-8,
        check_every=1,
    )

    assert found.steps.tolist() == [0] * B


def test_without_a_tolerance_every_iteration_is_taken() -> None:
    W = contraction()
    found = broyden(
        lambda y: (W @ y[..., None])[..., 0] + 1.0,
        torch.zeros(B, D, dtype=torch.float64),
        max_iterations=4,
        tol=0.0,
        check_every=1,
    )

    assert found.steps.tolist() == [4] * B


def test_the_tolerance_is_relative_to_the_size_of_the_state() -> None:
    """The same problem scaled by 1e-8 stops after the same number of steps: a state of
    1e-5 per cell (a scale 2 + 1e-5) is not 'converged' by an absolute 1e-3."""
    W = contraction()
    steps = []
    for scale in (1.0, 1e-8):
        b = scale * torch.ones(B, D, dtype=torch.float64)
        found = broyden(
            lambda y, b=b: (W @ y[..., None])[..., 0] + b,
            torch.zeros(B, D, dtype=torch.float64),
            max_iterations=20,
            tol=1e-3,
            check_every=1,
        )
        steps.append(found.steps.tolist())

    assert steps[0] == steps[1]
    assert max(steps[0]) < 20


def test_samples_are_solved_independently_of_their_batchmates() -> None:
    W = contraction()
    b = torch.randn(B, D, dtype=torch.float64)

    def solve_rows(rows: slice) -> torch.Tensor:
        return broyden(
            lambda y: (W[rows] @ y[..., None])[..., 0] + b[rows],
            torch.zeros_like(b[rows]),
            max_iterations=2 * D + 2,
            tol=1e-10,
            check_every=1,
        ).solution

    together = solve_rows(slice(None))
    alone = torch.cat([solve_rows(slice(i, i + 1)) for i in range(B)])

    torch.testing.assert_close(together, alone, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("damping", [1.0, 0.3])
def test_the_implicit_gradient_of_an_affine_map_is_the_inverse_jacobian_transpose(
    damping: float,
) -> None:
    """``y* = (I - W)^-1 b``, so for ``L = c . y*``: ``dL/db = (I - W)^-T c`` and
    ``dL/dW = dL/db y*^T``. Damping changes the iteration, not these."""
    W = contraction().requires_grad_()
    b = torch.randn(B, D, dtype=torch.float64, requires_grad=True)
    c = torch.randn(B, D, dtype=torch.float64)

    y, _ = solve(
        lambda y: (W @ y[..., None])[..., 0] + b,
        torch.zeros(B, D, dtype=torch.float64),
        config(damping=damping, max_iterations=200),
    )
    (c * y).sum().backward()

    eye = torch.eye(D, dtype=torch.float64)
    solution = torch.linalg.solve(eye - W.detach(), b.detach())
    grad_b = torch.linalg.solve((eye - W.detach()).mT, c)
    assert b.grad is not None
    assert W.grad is not None
    torch.testing.assert_close(b.grad, grad_b, atol=1e-8, rtol=0.0)
    torch.testing.assert_close(
        W.grad, grad_b[..., None] * solution[:, None, :], atol=1e-8, rtol=0.0
    )


@pytest.mark.parametrize(
    ("adjoint", "options", "expected"),
    [
        ("broyden", {}, "exact"),
        ("neumann", {"neumann_terms": 80}, "exact"),
        ("jacobian_free", {}, "identity"),
    ],
)
def test_each_adjoint_applies_the_inverse_it_names(
    adjoint: Literal["broyden", "neumann", "jacobian_free"],
    options: dict[str, int],
    expected: str,
) -> None:
    W = contraction(radius=0.5)
    b = torch.randn(B, D, dtype=torch.float64, requires_grad=True)
    c = torch.randn(B, D, dtype=torch.float64)

    y, info = solve(
        lambda y: (W @ y[..., None])[..., 0] + b,
        torch.zeros(B, D, dtype=torch.float64),
        config(adjoint=adjoint, max_iterations=200, **options),
    )
    (c * y).sum().backward()

    exact = torch.linalg.solve((torch.eye(D, dtype=torch.float64) - W).mT, c)
    assert b.grad is not None
    torch.testing.assert_close(
        b.grad, exact if expected == "exact" else c, atol=1e-7, rtol=0.0
    )
    assert "adjoint_nstep" in info


def test_the_implicit_gradient_matches_differentiating_through_the_iteration() -> None:
    """For a nonlinear contraction, against autograd through a converged unrolled
    iteration of the same map."""
    torch.manual_seed(1)
    W = 0.6 * contraction().requires_grad_()
    b = torch.randn(B, D, dtype=torch.float64, requires_grad=True)
    c = torch.randn(B, D, dtype=torch.float64)

    def g(y: torch.Tensor) -> torch.Tensor:
        return torch.tanh((W @ y[..., None])[..., 0]) + b

    y, _ = solve(g, torch.zeros(B, D, dtype=torch.float64), config(max_iterations=200))
    implicit = torch.autograd.grad((c * y).sum(), (W, b))

    unrolled = torch.zeros(B, D, dtype=torch.float64)
    for _ in range(300):
        unrolled = g(unrolled)
    reference = torch.autograd.grad((c * unrolled).sum(), (W, b))

    for got, want in zip(implicit, reference, strict=True):
        torch.testing.assert_close(got, want, atol=1e-7, rtol=0.0)


def test_without_a_graph_the_solution_itself_is_returned() -> None:
    W = contraction()
    b = torch.randn(B, D, dtype=torch.float64)

    with torch.no_grad():
        y, info = solve(
            lambda y: (W @ y[..., None])[..., 0] + b,
            torch.zeros(B, D, dtype=torch.float64),
            config(max_iterations=200),
        )

    expected = torch.linalg.solve(torch.eye(D, dtype=torch.float64) - W, b)
    torch.testing.assert_close(y, expected, atol=1e-8, rtol=0.0)
    assert not y.requires_grad
    assert "adjoint_nstep" not in info


def test_the_neumann_adjoint_is_the_truncated_series_in_the_jacobian_transpose() -> (
    None
):
    """Two terms are ``c + J^T c``; three, ``c + J^T c + (J^T)^2 c``."""
    W = contraction(radius=0.5)
    c = torch.randn(B, D, dtype=torch.float64)
    series = [c]
    for _ in range(2):
        series.append((W.mT @ series[-1][..., None])[..., 0])

    for terms in (2, 3):
        b = torch.randn(B, D, dtype=torch.float64, requires_grad=True)
        y, _ = solve(
            lambda y: (W @ y[..., None])[..., 0] + b,
            torch.zeros(B, D, dtype=torch.float64),
            config(adjoint="neumann", neumann_terms=terms, max_iterations=100),
        )
        (c * y).sum().backward()

        assert b.grad is not None
        torch.testing.assert_close(b.grad, sum(series[:terms]), atol=1e-9, rtol=0.0)


def test_the_iteration_is_damped() -> None:
    """One step of ``(1 - lam) y + lam g(y)`` from zero lands on ``lam * g(0)``."""
    W = contraction()
    b = torch.ones(B, D, dtype=torch.float64)

    with torch.no_grad():
        y, _ = solve(
            lambda y: (W @ y[..., None])[..., 0] + b,
            torch.zeros(B, D, dtype=torch.float64),
            config(damping=0.25, max_iterations=1, tol=0.0),
        )

    torch.testing.assert_close(y, 0.25 * b, atol=1e-14, rtol=0.0)


def test_converged_samples_leave_the_working_set_without_changing_any_result() -> None:
    """A sample whose map is nearly constant converges at once, another is slow: with
    ``restrict`` the converged one is no longer evaluated, and every sample still lands
    on the solution (and takes the number of steps) it does without it."""
    W = contraction()
    W[0] *= 0.05 / 0.7  # a fast contraction next to slow ones
    b = torch.randn(B, D, dtype=torch.float64)
    evaluated: list[int] = []

    def map_on(rows: slice | torch.Tensor):
        def fn(y: torch.Tensor) -> torch.Tensor:
            evaluated.append(y.shape[0])
            return (W[rows] @ y[..., None])[..., 0] + b[rows]

        return fn

    x0 = torch.zeros(B, D, dtype=torch.float64)
    plain = broyden(
        map_on(slice(None)), x0, max_iterations=2 * D + 2, tol=1e-8, check_every=2
    )
    evaluated_plain = sum(evaluated)
    evaluated.clear()
    compact = broyden(
        map_on(slice(None)),
        x0,
        max_iterations=2 * D + 2,
        tol=1e-8,
        check_every=2,
        restrict=map_on,
    )

    torch.testing.assert_close(compact.solution, plain.solution, atol=1e-12, rtol=0.0)
    assert compact.steps.tolist() == plain.steps.tolist()
    assert compact.steps[0] < compact.steps[1:].min()
    assert sum(evaluated) < evaluated_plain
