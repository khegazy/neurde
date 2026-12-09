# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The safeguarded scalar Newton direction.

The file holds the residual divided by a floored derivative, and the mask of the cells
that used the floor. The learned and the numeric entropy-root solvers share it. The
driver and the warm starts do not need it, so it is its own file in
``neurde.utils.newton``.
"""

from __future__ import annotations

import torch


def scalar_newton_direction(
    residual: torch.Tensor,
    derivative: torch.Tensor,
    *,
    derivative_floor: float,
    fallback_sign: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the Newton direction with a floored derivative.

    The result is ``residual / derivative`` and the mask of the floored cells. A
    derivative whose magnitude is at most *derivative_floor* becomes
    ``sign * derivative_floor``. With ``fallback_sign=None`` the sign is the sign of the
    derivative, and an exact zero counts as positive. A fixed ``fallback_sign`` serves
    specialized sign policies. The owning module passes the floor, typically the machine
    epsilon of the working dtype.

    Args:
        residual: The residual of each cell.
        derivative: The derivative of each cell, same shape as *residual*.
        derivative_floor: The least magnitude of the derivative that the function keeps.
        fallback_sign: The sign of a floored derivative. ``None`` keeps the sign of the
            derivative.

    Returns:
        The pair ``(direction, used_floor)``. The direction has the shape of *residual*.
        The boolean mask marks the cells whose derivative was at or below the floor.
    """
    used_fallback = derivative.abs() <= derivative_floor
    if fallback_sign is None:
        sign = derivative.sign()
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    else:
        sign = torch.full_like(derivative, fallback_sign)
    safe_derivative = torch.where(
        used_fallback,
        sign * derivative_floor,
        derivative,
    )
    return residual / safe_derivative, used_fallback
