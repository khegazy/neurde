# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A restarted GMRES for a linear operator on a torch vector, with a right preconditioner.

The Newton step of an implicit time scheme solves ``J x = -r`` for a Jacobian ``J`` that is
never built: a product ``J v`` costs a few shifts of the populations of every cell. The solve
is on the device that holds the populations, so the vectors stay tensors and nothing moves to
the host but the scalars of the Arnoldi process.

The file is separate from :mod:`neurde.utils.newton` because that package solves a small
nonlinear system in every cell, while this solve couples every cell of the grid. The
preconditioner is applied on the right. The method stores the preconditioned vectors, so a
preconditioner may change from one product to the next (flexible GMRES). The residual that
the tolerance bounds is the true one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class KrylovSolve:
    """
    The result of a GMRES solve.

    Args:
        solution: The vector ``x`` with ``A x`` close to the right-hand side.
        products: The number of products with the operator that the solve took.
        residual: The norm of the residual of ``solution`` relative to the norm of the
            right-hand side, as the Arnoldi process gives it.
    """

    solution: Tensor
    products: int
    residual: float


def gmres(
    operator: Callable[[Tensor], Tensor],
    rhs: Tensor,
    *,
    preconditioner: Callable[[Tensor], Tensor] | None = None,
    rtol: float,
    restart: int = 50,
    max_restarts: int = 4,
) -> KrylovSolve:
    """
    Solve ``operator(x) = rhs`` for ``x`` by restarted GMRES, starting from zero.

    A cycle builds at most *restart* Krylov vectors. A cycle that ends above the tolerance
    restarts from the residual of its solution. The solve ends when the relative residual is
    at most *rtol*, or after *max_restarts* cycles.

    Args:
        operator: The linear operator. It takes and returns a tensor of the shape of *rhs*.
        rhs: The right-hand side.
        preconditioner: An approximate inverse of the operator, applied on the right. ``None``
            applies none.
        rtol: The bound on the norm of the residual, relative to the norm of *rhs*.
        restart: The number of Krylov vectors of one cycle.
        max_restarts: The number of cycles.

    Returns:
        The solution, the number of products with the operator and the relative residual.
    """
    scale = torch.linalg.vector_norm(rhs).item()
    solution = torch.zeros_like(rhs)
    if scale == 0.0:
        return KrylovSolve(solution, 0, 0.0)
    products = 0
    relative = 1.0
    for cycle in range(max_restarts):
        residual = rhs
        if cycle > 0:
            residual = rhs - operator(solution)
            products += 1
        beta = torch.linalg.vector_norm(residual).item()
        relative = beta / scale
        if relative <= rtol:
            break
        basis = [residual / beta]
        preconditioned: list[Tensor] = []
        hessenberg: list[list[float]] = []
        rotations: list[tuple[float, float]] = []
        rhs_small = [beta]
        steps = 0
        for k in range(restart):
            z = basis[k] if preconditioner is None else preconditioner(basis[k])
            preconditioned.append(z)
            w = operator(z)
            products += 1
            column = []
            for j in range(k + 1):
                h = torch.dot(w.flatten(), basis[j].flatten()).item()
                w = w - h * basis[j]
                column.append(h)
            norm = torch.linalg.vector_norm(w).item()
            column.append(norm)
            for (c, s), value in zip(rotations, range(k)):
                top, bottom = column[value], column[value + 1]
                column[value] = c * top + s * bottom
                column[value + 1] = -s * top + c * bottom
            hypotenuse = math.hypot(column[k], column[k + 1])
            c, s = (
                (1.0, 0.0)
                if hypotenuse == 0.0
                else (
                    column[k] / hypotenuse,
                    column[k + 1] / hypotenuse,
                )
            )
            rotations.append((c, s))
            column[k] = hypotenuse
            column[k + 1] = 0.0
            rhs_small.append(-s * rhs_small[k])
            rhs_small[k] = c * rhs_small[k]
            hessenberg.append(column[: k + 1])
            steps = k + 1
            relative = abs(rhs_small[k + 1]) / scale
            if relative <= rtol or norm == 0.0:
                break
            basis.append(w / norm)
        y = [0.0] * steps
        for i in reversed(range(steps)):
            total = rhs_small[i] - sum(
                hessenberg[j][i] * y[j] for j in range(i + 1, steps)
            )
            y[i] = total / hessenberg[i][i]
        for coefficient, z in zip(y, preconditioned):
            solution = solution + coefficient * z
        if relative <= rtol:
            break
    return KrylovSolve(solution, products, relative)
