# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The restarted GMRES of ``neurde/utils/krylov.py`` on dense systems.

A dense solve is the oracle. The matrices are not symmetric, and their spectra sit away
from zero, as the Jacobian of a stage equation does.
"""

from __future__ import annotations

import pytest
import torch
from neurde.utils.krylov import gmres

SIZE = 40


def system(seed: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """A non-symmetric matrix with spectrum near 1, and a right-hand side."""
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.eye(SIZE, dtype=torch.float64) + 0.15 * torch.randn(
        SIZE, SIZE, generator=generator, dtype=torch.float64
    )
    rhs = torch.randn(SIZE, generator=generator, dtype=torch.float64)
    return matrix, rhs


def test_gmres_matches_a_dense_solve_to_the_tolerance() -> None:
    matrix, rhs = system()

    result = gmres(lambda x: matrix @ x, rhs, rtol=1e-12, restart=SIZE)

    exact = torch.linalg.solve(matrix, rhs)
    assert torch.allclose(result.solution, exact, atol=1e-9)
    assert result.residual <= 1e-12


def test_the_residual_it_reports_is_the_residual_of_its_solution() -> None:
    matrix, rhs = system(seed=9)

    result = gmres(lambda x: matrix @ x, rhs, rtol=1e-6, restart=SIZE)

    true = torch.linalg.vector_norm(matrix @ result.solution - rhs) / (
        torch.linalg.vector_norm(rhs)
    )
    assert result.residual <= 1e-6
    assert float(true) == pytest.approx(result.residual, rel=1e-6, abs=1e-12)


def test_an_exact_preconditioner_gives_the_solution_in_one_product() -> None:
    matrix, rhs = system()
    inverse = torch.linalg.inv(matrix)

    result = gmres(
        lambda x: matrix @ x,
        rhs,
        preconditioner=lambda x: inverse @ x,
        rtol=1e-10,
    )

    assert result.products == 1
    assert torch.allclose(result.solution, inverse @ rhs, atol=1e-9)


def test_a_restart_shorter_than_the_system_still_converges() -> None:
    matrix, rhs = system(seed=11)

    result = gmres(lambda x: matrix @ x, rhs, rtol=1e-8, restart=8, max_restarts=40)

    assert result.residual <= 1e-8
    assert torch.allclose(result.solution, torch.linalg.solve(matrix, rhs), atol=1e-6)


def test_a_zero_right_hand_side_gives_zero_with_no_product() -> None:
    matrix, _ = system()

    result = gmres(
        lambda x: matrix @ x, torch.zeros(SIZE, dtype=torch.float64), rtol=1e-8
    )

    assert result.products == 0
    assert not bool(result.solution.any())


def test_the_solve_works_on_a_tensor_that_is_not_a_vector() -> None:
    matrix, rhs = system()
    shaped = rhs.reshape(4, 10)

    result = gmres(
        lambda x: (matrix @ x.reshape(-1)).reshape(4, 10),
        shaped,
        rtol=1e-12,
        restart=SIZE,
    )

    assert result.solution.shape == shaped.shape
    assert torch.allclose(
        result.solution.reshape(-1), torch.linalg.solve(matrix, rhs), atol=1e-9
    )
