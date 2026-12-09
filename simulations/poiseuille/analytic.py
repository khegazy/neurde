# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plane Poiseuille flow, the exact steady profile of ``poiseuille/plates``.

A uniform body force ``g`` along the plates and a kinematic viscosity ``nu`` give
``nu u'' = -g``. With ``u = 0`` on the two faces, the solution is a parabola (Batchelor,
*An Introduction to Fluid Dynamics*, section 4.2).

The tests of the group import ``profile`` and ``peak_velocity``, and the cases
``plates`` and ``channel`` name this file as their reference. It has no solver code, so
a test compares a run with the formula alone.
"""

from __future__ import annotations

from torch import Tensor


def profile(y: Tensor, *, force: float, nu: float, low: float, high: float) -> Tensor:
    """
    Return the velocity ``u(y)`` between two faces.

    The velocity is ``u = g / (2 nu) (y - low) (high - y)``.

    Args:
        y: The positions across the channel. Any shape.
        force: The body force ``g`` along the plates, per unit mass.
        nu: The kinematic viscosity.
        low: The position of the lower face.
        high: The position of the upper face.

    Returns:
        The velocity, shaped like ``y``.
    """
    return force / (2.0 * nu) * (y - low) * (high - y)


def peak_velocity(*, force: float, nu: float, low: float, high: float) -> float:
    """
    Return the centre-line velocity ``g H^2 / (8 nu)``, with ``H = high - low``.

    Args:
        force: The body force ``g`` along the plates, per unit mass.
        nu: The kinematic viscosity.
        low: The position of the lower face.
        high: The position of the upper face.

    Returns:
        The velocity at the middle between the faces.
    """
    return force * (high - low) ** 2 / (8.0 * nu)
